from research_gym.benchmarks.intellect3_logic_solver_tranche_v0_23 import parse_arc_question, synthesize_arc

def test_arc_balanced_parser() -> None:
 q="Demonstration 1:\nInput: [[1,0],[0,1]]\nOutput: [[0,1],[1,0]]\nTest:\nInput: [[1,1],[0,0]]"
 pairs,test=parse_arc_question(q);assert pairs==[([[1,0],[0,1]],[[0,1],[1,0]])];assert test==[[1,1],[0,0]]

def test_arc_synthesizes_horizontal_flip() -> None:
 pairs=[([[1,2,3]],[[3,2,1]]),([[4,0,5]],[[5,0,4]])]
 assert synthesize_arc(pairs)([[6,7,8]])==[[8,7,6]]
