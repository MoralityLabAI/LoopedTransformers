"""Coordinate-free relational placement model; literal, search-free execution.

Coordinates occur only in graph metadata and the exact candidate executor.
The neural interface is eight scalar features, six edge types, and padding.
"""
from dataclasses import dataclass
import math
import torch
from torch import nn
from research_gym.scripts import learned_notch_controller_v0_1 as base

teacher = base.teacher


@dataclass
class Graph:
    features: torch.Tensor
    relations: torch.Tensor
    metadata: list
    entries: list
    chosen: int


def cells_from_bits(bits, width):
    cells = []
    while bits:
        low = bits & -bits
        cells.append(divmod(low.bit_length()-1, width))
        bits ^= low
    return tuple(cells)


def encode(prob, remaining, occupied, config):
    legal, chosen = base.legal_state(prob, remaining, occupied)
    if chosen is None:
        return None
    entries = [(i,j,p) for i in remaining for j,p in legal[i]]
    uncovered = prob["holes"] & ~occupied
    holes = cells_from_bits(uncovered, prob["width"])
    limits = config["graph"]
    counts = (len(entries),len(remaining),len(holes),len(entries)+len(remaining)+len(holes))
    for count,key in zip(counts,("maximum_candidates","maximum_pieces","maximum_holes","maximum_nodes")):
        if count > limits[key]:
            raise teacher.base.Unsupported("graph_"+key+"_exceeded")
    n = counts[-1]
    x = torch.zeros((n,8),dtype=torch.float32)
    edges = torch.eye(n,dtype=torch.long)
    x[:,6],x[:,7] = len(remaining)/8,len(holes)/128
    piece_nodes = {i:len(entries)+k for k,i in enumerate(remaining)}
    hole_start = len(entries)+len(remaining)
    sources = {i:tuple(sorted(prob["pieces"][i].cells)) for i in remaining}
    metadata = []
    for k,(i,j,p) in enumerate(entries):
        x[k,:6] = torch.tensor([1,0,0,prob["pieces"][i].area/64,
                                len(legal[i])/256,(p["bits"]&uncovered).bit_count()/128])
        metadata.append(("candidate",sources[i],tuple(sorted(map(tuple,p["cells"])))))
        node = piece_nodes[i]
        edges[k,node] = edges[node,k] = 2
        for h,(r,c) in enumerate(holes):
            if p["bits"] & (1 << (r*prob["width"]+c)):
                node = hole_start+h
                edges[k,node] = edges[node,k] = 3
        for other,(i2,j2,p2) in enumerate(entries[:k]):
            relation = 4 if i==i2 else 5 if p["bits"]&p2["bits"] else 0
            edges[k,other] = edges[other,k] = relation
    for i in remaining:
        k = piece_nodes[i]
        x[k,:6] = torch.tensor([0,1,0,prob["pieces"][i].area/64,len(legal[i])/256,0])
        metadata.append(("piece",sources[i]))
    for h,cell in enumerate(holes):
        k = hole_start+h
        x[k,:6] = torch.tensor([0,0,1,0,int((edges[k]==3).sum())/256,0])
        metadata.append(("hole",(cell,)))
    return Graph(x,edges,metadata,entries,chosen)


class RelationalBlock(nn.Module):
    def __init__(self, spec):
        super().__init__()
        d = spec["d_model"]
        self.heads = spec["nhead"]
        self.qkv = nn.Linear(d,3*d)
        self.out = nn.Linear(d,d)
        self.edge_bias = nn.Embedding(spec["relation_types"],self.heads)
        self.norm1 = nn.LayerNorm(d)
        self.ff1 = nn.Linear(d,spec["dim_feedforward"])
        self.ff2 = nn.Linear(spec["dim_feedforward"],d)
        self.norm2 = nn.LayerNorm(d)

    def forward(self, hidden, relations, padding):
        b,n,d = hidden.shape
        q,k,v = self.qkv(hidden).reshape(b,n,3,self.heads,d//self.heads).permute(2,0,3,1,4)
        scores = q @ k.transpose(-2,-1) / math.sqrt(d//self.heads)
        scores = scores + self.edge_bias(relations).permute(0,3,1,2)
        scores = scores.masked_fill(padding[:,None,None,:],float("-inf"))
        attended = (scores.softmax(-1) @ v).transpose(1,2).reshape(b,n,d)
        hidden = self.norm1(hidden+self.out(attended))
        return self.norm2(hidden+self.ff2(nn.functional.gelu(self.ff1(hidden))))


class Controller(nn.Module):
    def __init__(self, config, policy):
        super().__init__()
        if policy not in config["policies"]:
            raise ValueError("Unregistered graph policy")
        spec = config["architecture"]
        self.policy = policy
        self.encoder = nn.Linear(spec["input_features"],spec["d_model"])
        self.block = RelationalBlock(spec)
        self.head = nn.Linear(spec["d_model"],1)
        self.loops = 1 if policy=="single_visit_graph" else spec["shared_loops"]

    def forward(self, features, relations, padding):
        if self.policy=="relation_masked_graph":
            relations = torch.zeros_like(relations)
        hidden = self.encoder(features)
        for _ in range(self.loops):
            hidden = self.block(hidden,relations,padding)
        return self.head(hidden).squeeze(-1)


def labelled_graph(prob, state, config):
    graph = encode(prob,tuple(state["remaining"]),state["occupied"],config)
    if graph is None or graph.chosen!=state["chosen"]:
        raise RuntimeError("Prepared MRV state changed")
    labels = dict(state["labels"])
    candidates = [j for i,j,p in graph.entries if i==graph.chosen]
    if set(labels)!=set(candidates) or len(labels)!=len(state["labels"]):
        raise RuntimeError("Prepared label candidate set changed")
    targets = torch.full((len(graph.features),),-1.0)
    for k,(i,j,p) in enumerate(graph.entries):
        if i==graph.chosen:
            if labels[j] not in (0,1):
                raise RuntimeError("Nonbinary label")
            targets[k] = labels[j]
    return graph,targets


def batch(encoded):
    if not encoded:
        raise ValueError("Empty batch")
    n = max(len(g.features) for g,y in encoded)
    x = torch.zeros((len(encoded),n,8))
    edges = torch.zeros((len(encoded),n,n),dtype=torch.long)
    pad = torch.ones((len(encoded),n),dtype=torch.bool)
    targets = torch.full((len(encoded),n),-1.0)
    for k,(g,y) in enumerate(encoded):
        length = len(g.features)
        x[k,:length],edges[k,:length,:length],pad[k,:length],targets[k,:length] = (
            g.features,g.relations,False,y)
    return x,edges,pad,targets


def scores(model, graph):
    with torch.no_grad():
        return model(graph.features[None],graph.relations[None],
                     torch.zeros((1,len(graph.features)),dtype=torch.bool))[0]


def rollout(prob, program, teacher_config, config, model):
    """Commit one MRV argmax per step; terminal check never repairs a choice."""
    remaining = tuple(range(len(prob["pieces"])))
    occupied,certificate,decisions = 0,[],[]
    while remaining:
        try:
            graph = encode(prob,remaining,occupied,config)
        except teacher.base.Unsupported as exc:
            return {"prediction":None,"reason":str(exc),"decisions":decisions}
        if graph is None:
            return {"prediction":None,"reason":"no_legal_remaining_piece","decisions":decisions}
        logits = scores(model,graph)
        indices = [k for k,(i,j,p) in enumerate(graph.entries) if i==graph.chosen]
        selected = max(indices,key=lambda k:float(logits[k]))
        if float(logits[selected]) < 0:
            return {"prediction":None,"reason":"model_refused","decisions":decisions}
        i,j,p = graph.entries[selected]
        occupied |= p["bits"]
        certificate.append({"piece_id":i,"translation":p["translation"],"destination_cells":p["cells"]})
        decisions.append({"piece_id":i,"candidate_index":j,"occupied":occupied})
        remaining = tuple(k for k in remaining if k!=i)
    output = teacher.render(prob["grid"],program,certificate)
    try:
        teacher.verify_certificate(prob["grid"],program,output,certificate,teacher_config)
    except ValueError as exc:
        return {"prediction":None,"reason":"invalid_final_certificate:"+str(exc),"decisions":decisions}
    return {"prediction":output,"reason":None,"decisions":decisions,"certificate":certificate}


def graph_assignment_valid(graph, selected):
    """Independent one-assignment graph check, never called by inference."""
    if len(set(selected))!=len(selected):
        return False
    n = len(graph.features)
    if any(k<0 or k>=n or graph.features[k,0]!=1 for k in selected):
        return False
    pieces = [k for k in range(n) if graph.features[k,1]==1]
    holes = [k for k in range(n) if graph.features[k,2]==1]
    return (all(sum(int(graph.relations[k,p]==2) for k in selected)==1 for p in pieces)
            and all(any(graph.relations[k,h]==3 for k in selected) for h in holes)
            and not any(graph.relations[a,b] in (4,5) for i,a in enumerate(selected) for b in selected[:i]))


def rotate_cells(cells, height, width, turns):
    for _ in range(turns%4):
        cells = [(c,height-1-r) for r,c in cells]
        height,width = width,height
    return tuple(sorted(cells))


def rotated_state(prob, remaining, occupied, program, teacher_config, turns):
    grid = prob["grid"]
    for _ in range(turns%4):
        grid = [list(row) for row in zip(*grid[::-1])]
    rotated = base.problem(grid,program,teacher_config)
    index = {tuple(sorted(p.cells)):i for i,p in enumerate(rotated["pieces"])}
    mapped = tuple(sorted(index[rotate_cells(prob["pieces"][i].cells,prob["height"],prob["width"],turns)]
                          for i in remaining))
    cells = rotate_cells(cells_from_bits(occupied,prob["width"]),prob["height"],prob["width"],turns)
    return rotated,mapped,teacher.mask(cells,rotated["width"])


def rotation_bijection(graph, rotated, height, width, turns):
    transformed = [(key[0],*(rotate_cells(cells,height,width,turns) for cells in key[1:]))
                   for key in graph.metadata]
    index = {key:i for i,key in enumerate(rotated.metadata)}
    if len(index)!=len(rotated.metadata) or set(transformed)!=set(index) or len(transformed)!=len(index):
        raise RuntimeError("Rotation node bijection failed")
    order = torch.tensor([index[key] for key in transformed],dtype=torch.long)
    if (not torch.equal(graph.features,rotated.features[order]) or
        not torch.equal(graph.relations,rotated.relations[order][:,order])):
        raise RuntimeError("Rotation graph isomorphism failed")
    return order

