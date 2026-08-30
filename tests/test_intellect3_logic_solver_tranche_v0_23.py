from research_gym.benchmarks.intellect3_logic_solver_tranche_v0_23 import (
 SolverError,
 _decorate_opposite_color_corner_markers,
 _propagate_reflected_shape_tiles,
 parse_arc_question,
 synthesize_arc,
)

def test_arc_balanced_parser() -> None:
 q="Demonstration 1:\nInput: [[1,0],[0,1]]\nOutput: [[0,1],[1,0]]\nTest:\nInput: [[1,1],[0,0]]"
 pairs,test=parse_arc_question(q);assert pairs==[([[1,0],[0,1]],[[0,1],[1,0]])];assert test==[[1,1],[0,0]]

def test_arc_synthesizes_horizontal_flip() -> None:
 pairs=[([[1,2,3]],[[3,2,1]]),([[4,0,5]],[[5,0,4]])]
 assert synthesize_arc(pairs)([[6,7,8]])==[[8,7,6]]

def test_arc_selects_different_center_of_three_by_three_frame() -> None:
 pairs=[([[4,4,4],[4,2,4],[4,4,4]],[[2]]),([[3,3,3],[3,8,3],[3,3,3]],[[8]])]
 assert synthesize_arc(pairs)([[1,1,1],[1,6,1],[1,1,1]])==[[6]]

def test_arc_selects_region_with_most_sparse_markers() -> None:
 pairs=[(
  [[4,4,0,0],[4,6,0,6],[8,6,1,1],[8,6,1,1]],
  [[8]],
 ),(
  [[3,3,2,2],[3,1,2,1],[8,8,2,1],[8,8,2,1]],
  [[2]],
 )]
 test=[[3,4,2,2],[3,3,2,4],[1,1,2,4],[1,1,2,4]]
 assert synthesize_arc(pairs)(test)==[[2]]

def test_arc_fills_solid_rectangle_interiors_with_eight() -> None:
 source=[[0,0,0,0,0,0],[0,2,2,2,2,0],[0,2,2,2,2,0],[0,2,2,2,2,0],[0,2,2,2,2,0],[0,0,0,0,0,0]]
 target=[[0,0,0,0,0,0],[0,2,2,2,2,0],[0,2,8,8,2,0],[0,2,8,8,2,0],[0,2,2,2,2,0],[0,0,0,0,0,0]]
 program=synthesize_arc([(source,target)])
 test=[[0,0,0,0,0],[0,3,3,3,0],[0,3,3,3,0],[0,3,3,3,0],[0,0,0,0,0]]
 assert program(test)==[[0,0,0,0,0],[0,3,3,3,0],[0,3,8,3,0],[0,3,3,3,0],[0,0,0,0,0]]

def test_arc_extracts_unique_horizontally_symmetric_component() -> None:
 pairs=[(
  [[0,2,2,0,0,0,0],[0,0,2,2,0,4,4],[0,0,0,0,0,4,4],[0,0,0,0,0,0,0]],
  [[4,4],[4,4]],
 )]
 test=[[0,3,3,0,0,0],[0,0,3,3,0,5],[0,0,0,0,5,5],[0,6,0,6,0,0],[0,6,6,6,0,0]]
 assert synthesize_arc(pairs)(test)==[[6,0,6],[6,6,6]]

def test_arc_extracts_largest_monochrome_frame_interior() -> None:
 source=[[0,0,0,0,0,1],[0,2,2,2,2,0],[0,2,7,8,2,0],[0,2,6,5,2,0],[0,2,2,2,2,0],[1,0,0,0,0,0]]
 target=[[7,8],[6,5]]
 program=synthesize_arc([(source,target)])
 test=[[3,3,3,3,3],[3,4,1,0,3],[3,2,8,7,3],[3,3,3,3,3]]
 assert program(test)==[[4,1,0],[2,8,7]]

def test_arc_recolors_pattern_cells_inside_marker_bbox() -> None:
 source=[[1,0,1,0,1],[0,8,1,8,0],[1,1,8,1,1],[0,8,1,8,0],[1,0,1,0,1]]
 target=[[1,0,1,0,1],[0,8,3,8,0],[1,3,8,3,1],[0,8,3,8,0],[1,0,1,0,1]]
 program=synthesize_arc([(source,target)])
 test=[[1,0,1,0,1,0],[0,8,0,1,8,1],[1,0,8,1,1,0],[0,8,1,0,8,1],[1,0,1,0,1,0]]
 assert program(test)==[[1,0,1,0,1,0],[0,8,0,3,8,1],[1,0,8,3,3,0],[0,8,3,0,8,1],[1,0,1,0,1,0]]

def test_arc_expands_marked_opposite_corners_into_blocks() -> None:
 pairs=[(
  [[3,3,0],[3,2,0],[0,0,0]],
  [[3,3,3,0,0,0,0],[3,3,3,0,0,0,0],[3,3,3,0,0,0,0],[0,0,0,3,3,3,0],[0,0,0,3,3,3,0],[0,0,0,3,3,3,0],[0,0,0,0,0,0,0]],
 )]
 program=synthesize_arc(pairs)
 test=[[0,4,4],[0,9,4],[0,0,0]]
 assert program(test)==[[0,0,0,0,4,4,4],[0,0,0,0,4,4,4],[0,0,0,0,4,4,4],[0,4,4,4,0,0,0],[0,4,4,4,0,0,0],[0,4,4,4,0,0,0],[0,0,0,0,0,0,0]]

def test_arc_overlays_separator_quadrants_in_row_major_priority() -> None:
 source=[[2,0,1,4,0],[0,2,1,0,4],[1,1,1,1,1],[8,0,1,6,6],[0,8,1,0,6]]
 target=[[2,6],[0,2]]
 program=synthesize_arc([(source,target)])
 test=[[0,3,1,5,0],[3,0,1,0,5],[1,1,1,1,1],[7,7,1,6,0],[0,7,1,0,6]]
 assert program(test)==[[5,3],[3,5]]

def test_arc_extends_beams_from_unique_rectangle_edge_markers() -> None:
 source=[[0,0,0,0,0,0],[0,0,3,3,0,0],[0,0,2,3,0,0],[0,0,3,3,0,0],[0,0,0,0,0,0]]
 target=[[0,0,0,0,0,0],[3,3,3,3,0,0],[2,2,2,3,0,0],[3,3,3,3,0,0],[0,0,0,0,0,0]]
 program=synthesize_arc([(source,target)])
 test=[[0,0,0,0,0,0],[0,0,0,0,0,0],[0,5,7,5,0,0],[0,5,5,5,0,0],[0,0,0,0,0,0]]
 assert program(test)==[[0,5,7,5,0,0],[0,5,7,5,0,0],[0,5,7,5,0,0],[0,5,5,5,0,0],[0,0,0,0,0,0]]

def test_arc_fills_periodic_three_row_weave_regions() -> None:
 source=[[5,0,0,0,5,0,0,0,5,0],[0,5,0,5,0,5,0,5,0,5],[0,0,5,0,0,0,5,0,0,0]]
 target=[[5,0,0,0,5,8,8,8,5,0],[8,5,0,5,0,5,8,5,0,5],[8,8,5,0,0,0,5,0,0,0]]
 program=synthesize_arc([(source,target)])
 test=[[5,0,0,0,5,0,0,0,5,0,0,0,5,0,0],[0,5,0,5,0,5,0,5,0,5,0,5,0,5,0],[0,0,5,0,0,0,5,0,0,0,5,0,0,0,5]]
 assert program(test)==[[5,0,0,0,5,8,8,8,5,0,0,0,5,0,0],[8,5,0,5,0,5,8,5,0,5,0,5,8,5,0],[8,8,5,0,0,0,5,0,0,0,5,8,8,8,5]]

def test_arc_colors_smallest_and_largest_background_regions() -> None:
 source=[[0,2,0,0,2,0,0,0] for _ in range(5)]
 target=[[8,2,0,0,2,1,1,1] for _ in range(5)]
 program=synthesize_arc([(source,target)])
 test=[[0,0,2,0,0,2,0,0,0] for _ in range(5)]
 assert program(test)==[[8,8,2,8,8,2,1,1,1] for _ in range(5)]

def test_arc_summarizes_zero_separated_monochrome_panels() -> None:
 source=[[2,2,0,3,0],[2,0,0,3,3],[0,0,0,0,0],[4,0,0,5,5],[4,4,0,0,5]]
 target=[[2,3],[4,5]]
 program=synthesize_arc([(source,target)])
 test=[[6,0,0,7,7,0,8],[6,6,0,0,7,0,8],[0,0,0,0,0,0,0],[1,1,0,2,0,0,3],[0,1,0,2,2,0,3]]
 assert program(test)==[[6,7,8],[1,2,3]]

def test_arc_mirrors_uniform_top_prefix_to_bottom() -> None:
 source=[[2,2,2],[3,3,3],[0,0,0],[0,0,0],[0,0,0],[0,0,0]]
 target=[[2,2,2],[3,3,3],[0,0,0],[0,0,0],[3,3,3],[2,2,2]]
 program=synthesize_arc([(source,target)])
 test=[[4,4],[5,5],[6,6],[0,0],[0,0],[0,0],[0,0],[0,0]]
 assert program(test)==[[4,4],[5,5],[6,6],[0,0],[0,0],[6,6],[5,5],[4,4]]

def test_arc_expands_seed_rows_from_two_color_template() -> None:
 source=[[0,0,0,0,0,0],[2,2,3,2,3,3],[0,0,0,0,0,0],[8,8,4,0,0,0],[0,0,0,0,0,0]]
 target=[[0,0,0,0,0,0],[2,2,3,2,3,3],[0,0,0,0,0,0],[8,8,4,8,4,4],[0,0,0,0,0,0]]
 program=synthesize_arc([(source,target)])
 test=[[5,6,5,6,6,5],[0,0,0,0,0,0],[1,2,0,0,0,0],[0,0,0,0,0,0],[7,8,0,0,0,0]]
 assert program(test)==[[5,6,5,6,6,5],[0,0,0,0,0,0],[1,2,1,2,2,1],[0,0,0,0,0,0],[7,8,7,8,8,7]]

def test_arc_floods_background_regions_touching_seed_color() -> None:
 source=[[0,0,2,0,0],[0,1,2,0,0],[0,0,2,0,3],[2,2,2,0,0]]
 target=[[1,1,2,0,0],[1,1,2,0,0],[1,1,2,0,3],[2,2,2,0,0]]
 program=synthesize_arc([(source,target)])
 test=[[0,1,0,2,0],[0,0,0,2,0],[2,2,2,2,0],[0,0,5,0,0]]
 assert program(test)==[[1,1,1,2,0],[1,1,1,2,0],[2,2,2,2,0],[0,0,5,0,0]]

def test_arc_stamps_oriented_reference_at_endpoint_pairs() -> None:
 reference=[[2,5,5],[5,5,0],[5,0,3]]
 source=[[0]*10 for _ in range(10)]
 for row in range(3):
  for col in range(3): source[1+row][1+col]=reference[row][col]
 source[6][2]=2;source[8][4]=3
 target=[row[:] for row in source]
 for row in range(3):
  for col in range(3): target[6+row][2+col]=reference[row][col]
 program=synthesize_arc([(source,target)])
 test=[[0]*10 for _ in range(10)]
 for row in range(3):
  for col in range(3): test[1+row][1+col]=reference[row][col]
 test[6][7]=2;test[8][5]=3
 expected=[row[:] for row in test]
 oriented=[[5,5,2],[0,5,5],[3,0,5]]
 for row in range(3):
  for col in range(3): expected[6+row][5+col]=oriented[row][col]
 assert program(test)==expected

def test_arc_prepends_vertical_reflection_before_original() -> None:
 pairs=[([[1,2],[3,4],[5,6]],[[5,6],[3,4],[1,2],[1,2],[3,4],[5,6]])]
 assert synthesize_arc(pairs)([[7,8],[9,0]])==[[9,0],[7,8],[7,8],[9,0]]

def test_arc_completes_learned_three_cell_line_motifs() -> None:
 source=[[0]*9 for _ in range(9)]
 source[1][1:4]=[2,5,2]
 source[4][1]=3;source[5][2]=6;source[6][3]=3
 source[1][6]=5
 source[7][5]=2;source[7][7]=2
 source[5][6]=6
 target=[row[:] for row in source]
 target[1][5]=2;target[1][7]=2
 target[7][6]=5
 target[4][5]=3;target[6][7]=3
 program=synthesize_arc([(source,target)])
 assert program(source)==target

def test_arc_tiles_colored_pattern_with_monochrome_mask() -> None:
 source=[[2,0,1,1],[0,3,1,0]]
 target=[[2,2,0,0],[2,0,0,0],[0,0,3,3],[0,0,3,0]]
 program=synthesize_arc([(source,target)])
 test=[[4,0],[5,6],[0,8],[8,0]]
 assert program(test)==[[0,4,0,0],[4,0,0,0],[0,5,0,6],[5,0,6,0]]

def test_arc_encodes_marker_column_as_uniform_row_color() -> None:
 pairs=[(
  [[7,0,0,0],[0,7,0,0],[0,0,7,0],[0,0,0,7]],
  [[2,2,2,2],[3,3,3,3],[4,4,4,4],[5,5,5,5]],
 )]
 test=[[0,0,7,0],[7,0,0,0],[0,0,0,7]]
 assert synthesize_arc(pairs)(test)==[[4,4,4,4],[2,2,2,2],[5,5,5,5]]

def test_arc_projects_two_by_two_seed_diagonally_outward() -> None:
 source=[[0]*6 for _ in range(6)]
 source[2][2:4]=[1,2];source[3][2:4]=[3,4]
 target=[[4,4,0,0,3,3],[4,4,0,0,3,3],[0,0,1,2,0,0],[0,0,3,4,0,0],[2,2,0,0,1,1],[2,2,0,0,1,1]]
 program=synthesize_arc([(source,target)])
 test=[[0]*6 for _ in range(6)]
 test[3][2:4]=[5,6];test[4][2:4]=[7,8]
 assert program(test)==[[0,0,0,0,0,0],[8,8,0,0,7,7],[8,8,0,0,7,7],[0,0,5,6,0,0],[0,0,7,8,0,0],[6,6,0,0,5,5]]

def test_arc_learns_corner_labels_for_two_by_two_blocks() -> None:
 source=[[0]*6 for _ in range(6)]
 source[2][2:4]=[5,5];source[3][2:4]=[5,5]
 target=[row[:] for row in source]
 for row,col,value in ((1,1,6),(1,4,7),(4,1,8),(4,4,9)):target[row][col]=value
 program=synthesize_arc([(source,target)])
 test=[[0]*9 for _ in range(9)]
 for top,left in ((1,1),(5,5)):
  test[top][left:left+2]=[5,5];test[top+1][left:left+2]=[5,5]
 expected=[row[:] for row in test]
 for top,left in ((1,1),(5,5)):
  for dr,dc,value in ((-1,-1,6),(-1,2,7),(2,-1,8),(2,2,9)):expected[top+dr][left+dc]=value
 assert program(test)==expected

def test_arc_shifts_objects_right_while_anchoring_bottom_and_right() -> None:
 source=[[0]*7 for _ in range(7)]
 source[1][1:4]=[6,6,6];source[2][1]=6;source[2][4]=6;source[3][2]=6;source[3][5]=6;source[4][3:6]=[6,6,6]
 target=[[0]*7 for _ in range(7)]
 target[1][2:5]=[6,6,6];target[2][2]=6;target[2][5]=6;target[3][3]=6;target[3][5]=6;target[4][3:6]=[6,6,6]
 program=synthesize_arc([(source,target)])
 assert program(source)==target

def test_arc_repeats_foreground_band_vertically_with_phase() -> None:
 source=[[0,0,0],[0,0,0],[2,0,2],[2,2,2],[0,0,0],[0,0,0],[0,0,0]]
 target=[[2,0,2],[2,2,2],[2,0,2],[2,2,2],[2,0,2],[2,2,2],[2,0,2]]
 program=synthesize_arc([(source,target)])
 test=[[0,0],[0,0],[0,0],[3,0],[0,3],[0,0],[0,0],[0,0]]
 assert program(test)==[[0,3],[3,0],[0,3],[3,0],[0,3],[3,0],[0,3],[3,0]]

def test_arc_marks_rows_and_columns_with_most_background() -> None:
 source=[
  [2,2,0,0,0,0],
  [2,0,0,0,0,0],
  [0,0,2,2,0,0],
  [0,0,2,0,0,0],
  [0,0,0,0,2,2],
  [0,0,0,0,2,0],
 ]
 target=[
  [2,2,0,3,0,3],
  [2,3,3,3,3,3],
  [0,3,2,2,0,3],
  [3,3,2,3,3,3],
  [0,3,0,3,2,2],
  [3,3,3,3,2,3],
 ]
 program=synthesize_arc([(source,target)])
 test=[
  [8,8,0,0,0],
  [8,0,0,0,0],
  [0,0,8,8,0],
  [0,0,8,0,0],
  [0,0,0,0,8],
 ]
 assert program(test)==[
  [8,8,0,3,3],
  [8,3,3,3,3],
  [0,3,8,8,3],
  [3,3,8,3,3],
  [3,3,3,3,8],
 ]

def test_arc_intersects_equal_panels_across_separator() -> None:
 source=[
  [1,1,0,5,0,1,0],
  [0,0,1,5,1,1,1],
  [1,1,0,5,0,1,0],
 ]
 target=[[0,2,0],[0,0,2],[0,2,0]]
 program=synthesize_arc([(source,target)])
 test=[
  [1,1,0],
  [0,0,1],
  [1,1,0],
  [5,5,5],
  [0,1,0],
  [1,1,1],
  [0,1,0],
 ]
 assert program(test)==[[0,2,0],[0,0,2],[0,2,0]]

def test_arc_extends_framed_rectangle_to_detached_marker() -> None:
 source=[[0]*10 for _ in range(8)]
 for row in range(2,6):
  for col in range(1,5):source[row][col]=2 if row in (2,5) or col in (1,4) else 1
 source[3][8]=8
 target=[[0]*10 for _ in range(8)]
 for row in range(2,6):
  for col in range(1,9):target[row][col]=2 if row in (2,5) or col in (1,8) else 1
 program=synthesize_arc([(source,target)])
 test=[[0]*8 for _ in range(10)]
 for row in range(5,9):
  for col in range(2,6):test[row][col]=6 if row in (5,8) or col in (2,5) else 4
 test[1][3]=8
 expected=[[0]*8 for _ in range(10)]
 for row in range(1,9):
  for col in range(2,6):expected[row][col]=6 if row in (1,8) or col in (2,5) else 4
 assert program(test)==expected

def test_arc_recolors_alternating_cells_on_diagonal_runs() -> None:
 source=[[0]*7 for _ in range(6)]
 for row,col in ((0,1),(1,2),(2,3),(3,4),(3,0),(4,1),(5,2)):source[row][col]=3
 target=[row[:] for row in source]
 for row,col in ((1,2),(3,4),(4,1)):target[row][col]=4
 program=synthesize_arc([(source,target)])
 test=[[0]*7 for _ in range(6)]
 for row,col in ((0,5),(1,4),(2,3),(3,2),(4,1),(2,6),(3,5),(4,4),(5,3)):test[row][col]=6
 expected=[row[:] for row in test]
 for row,col in ((1,4),(3,2),(3,5),(5,3)):expected[row][col]=4
 assert program(test)==expected

def test_arc_grows_opposed_triangles_from_left_bar() -> None:
 source=[[0]*8 for _ in range(7)]
 source[3][:3]=[2,2,2]
 target=[row[:] for row in source]
 for row in range(3):target[row][:6-row]=[3]*(6-row)
 target[4][:2]=[1,1];target[5][0]=1
 program=synthesize_arc([(source,target)])
 test=[[0]*9 for _ in range(8)]
 test[2][:4]=[6]*4
 expected=[row[:] for row in test]
 expected[0][:6]=[3]*6;expected[1][:5]=[3]*5
 expected[3][:3]=[1]*3;expected[4][:2]=[1]*2;expected[5][0]=1
 assert program(test)==expected

def test_arc_recolors_solid_rectangles_by_local_depth() -> None:
 source=[[0]*6 for _ in range(6)]
 for row in range(1,5):
  for col in range(5):source[row][col]=5
 target=[row[:] for row in source]
 for row in range(1,5):
  for col in range(5):target[row][col]=1 if row in (1,4) and col in (0,4) else 4 if row in (1,4) or col in (0,4) else 2
 program=synthesize_arc([(source,target)])
 test=[[0]*10 for _ in range(9)]
 for top,bottom,left,right in ((0,3,0,3),(5,8,5,9)):
  for row in range(top,bottom+1):
   for col in range(left,right+1):test[row][col]=6
 expected=[row[:] for row in test]
 for top,bottom,left,right in ((0,3,0,3),(5,8,5,9)):
  for row in range(top,bottom+1):
   for col in range(left,right+1):expected[row][col]=1 if row in (top,bottom) and col in (left,right) else 4 if row in (top,bottom) or col in (left,right) else 2
 assert program(test)==expected

def test_arc_crops_unique_monochrome_anomaly_frame() -> None:
 source=[[(row+col)%2 for col in range(12)] for row in range(10)]
 for row in range(2,8):
  for col in range(3,10):
   if row in (2,7) or col in (3,9):source[row][col]=7
 target=[row[3:10] for row in source[2:8]]
 program=synthesize_arc([(source,target)])
 test=[[(row+col)%3 for col in range(11)] for row in range(9)]
 for row in range(1,7):
  for col in range(2,8):
   if row in (1,6) or col in (2,7):test[row][col]=8
 assert program(test)==[row[2:8] for row in test[1:7]]

def test_arc_summarizes_and_mirrors_uniform_panel_lattice() -> None:
 panel_colors=[[1,0,3],[2,4,0],[0,3,1]]
 source=[]
 for panel_row,colors in enumerate(panel_colors):
  if panel_row:source.append([9]*11)
  for _ in range(2):source.append([value for index,color in enumerate(colors) for value in (([9] if index else [])+[color]*3)])
 target=[row[::-1] for row in panel_colors]
 program=synthesize_arc([(source,target)])
 test_colors=[[5,0],[2,6],[0,1],[4,3]]
 test=[]
 for panel_row,colors in enumerate(test_colors):
  if panel_row:test.append([8]*7)
  for _ in range(3):test.append([value for index,color in enumerate(colors) for value in (([8] if index else [])+[color]*3)])
 assert program(test)==[row[::-1] for row in test_colors]

def test_arc_outputs_columns_for_tied_largest_components() -> None:
 source=[[0]*10 for _ in range(8)]
 for row,col in ((1,1),(2,1),(2,2),(3,1),(1,5),(1,6),(2,6),(3,6),(5,8),(6,8),(6,9)):source[row][col]=2 if col<4 else 4 if col<8 else 7
 target=[[2,4] for _ in range(4)]
 program=synthesize_arc([(source,target)])
 test=[[0]*11 for _ in range(9)]
 objects=((5,((1,1),(2,0),(2,1),(2,2),(3,1))), (3,((0,5),(1,5),(2,5),(3,5),(4,5))), (8,((5,8),(5,9),(6,9),(7,9),(7,10))), (6,((7,3),(8,3))))
 for color,cells in objects:
  for row,col in cells:test[row][col]=color
 assert program(test)==[[5,3,8] for _ in range(5)]

def test_arc_extends_rays_from_missing_l_triomino_corners() -> None:
 source=[[0]*9 for _ in range(9)]
 for row,col in ((2,1),(3,1),(3,2),(5,6),(5,7),(6,7)):source[row][col]=7
 target=[row[:] for row in source]
 for row,col in ((1,3),(0,4),(7,5),(8,4)):target[row][col]=7
 program=synthesize_arc([(source,target)])
 test=[[0]*10 for _ in range(10)]
 for row,col in ((3,4),(4,3),(4,4),(5,6),(5,7),(6,6),(7,1),(7,2),(8,1)):test[row][col]=8
 expected=[row[:] for row in test]
 for row,col in ((2,2),(1,1),(0,0),(7,8),(8,9),(9,3)):expected[row][col]=8
 assert program(test)==expected

def test_arc_recolors_shape_matching_framed_exemplar() -> None:
 source=[[0]*9 for _ in range(8)]
 source[3][:4]=[5]*4
 for row in range(4):source[row][3]=5
 for row,col in ((0,1),(1,0),(1,1),(5,6),(6,5),(6,6),(4,1),(4,2)):source[row][col]=2 if row<2 else 7 if col>4 else 4
 target=[row[:] for row in source]
 for row,col in ((5,6),(6,5),(6,6)):target[row][col]=5
 program=synthesize_arc([(source,target)])
 test=[[0]*10 for _ in range(10)]
 test[3][:4]=[6]*4
 for row in range(4):test[row][3]=6
 for row,col in ((0,1),(1,0),(1,1),(1,2),(6,6),(7,5),(7,6),(7,7),(5,1),(6,1),(7,1)):test[row][col]=3 if row<2 else 8 if col>4 else 4
 expected=[row[:] for row in test]
 for row,col in ((6,6),(7,5),(7,6),(7,7)):expected[row][col]=6
 assert program(test)==expected

def test_arc_connects_aligned_singletons_to_two_by_two_hub() -> None:
 source=[[0]*8 for _ in range(8)]
 for row in (3,4):source[row][3:5]=[3,3]
 source[3][0]=5;source[7][4]=6;source[0][0]=8
 target=[row[:] for row in source]
 target[3][1:3]=[5,5];target[5][4]=6;target[6][4]=6
 program=synthesize_arc([(source,target)])
 test=[[0]*9 for _ in range(8)]
 for row in (2,3):test[row][1:3]=[7,7]
 test[2][8]=8;test[7][1]=4;test[0][5]=6
 expected=[row[:] for row in test]
 expected[2][3:8]=[8]*5;expected[4][1]=4;expected[5][1]=4;expected[6][1]=4
 assert program(test)==expected

def test_arc_extracts_and_recolors_four_corner_box_interior() -> None:
 source=[[0]*10 for _ in range(9)]
 for row,col in ((1,1),(1,8),(6,1),(6,8)):source[row][col]=4
 for row,col in ((2,3),(3,2),(3,3),(4,6),(5,5)):source[row][col]=7
 target=[[4 if value else 0 for value in row[2:8]] for row in source[2:6]]
 program=synthesize_arc([(source,target)])
 test=[[0]*12 for _ in range(10)]
 for row,col in ((0,2),(0,10),(8,2),(8,10)):test[row][col]=6
 for row,col in ((1,4),(2,3),(4,7),(6,9),(7,5)):test[row][col]=8
 assert program(test)==[[6 if value else 0 for value in row[3:10]] for row in test[1:8]]

def test_arc_connects_directed_markers_with_orthogonal_path() -> None:
 source=[[0]*12 for _ in range(9)]
 source[2][1]=8;source[7][10]=2
 target=[row[:] for row in source]
 for row in range(3,8):target[row][1]=4
 for col in range(1,10):target[7][col]=4
 program=synthesize_arc([(source,target)])
 test=[[0]*10 for _ in range(10)]
 test[1][8]=2;test[8][2]=8
 expected=[row[:] for row in test]
 for col in range(2,8):expected[1][col]=4
 for row in range(1,8):expected[row][2]=4
 assert program(test)==expected

def test_arc_projects_inner_markers_to_opposite_outer_corners() -> None:
 source=[[0]*10 for _ in range(10)]
 for row in range(2,7):
  for col in range(3,8):
   if row in (2,6) or col in (3,7):source[row][col]=8
 for row,col,value in ((3,4,1),(3,6,2),(5,4,3),(5,6,4)):source[row][col]=value
 target=[row[:] for row in source]
 for row,col in ((3,4),(3,6),(5,4),(5,6)):target[row][col]=0
 for row,col,value in ((7,8,1),(7,2,2),(1,8,3),(1,2,4)):target[row][col]=value
 program=synthesize_arc([(source,target)])
 test=[[0]*12 for _ in range(11)]
 for row in range(3,9):
  for col in range(2,9):
   if row in (3,8) or col in (2,8):test[row][col]=7
 for row,col,value in ((4,3,6),(4,7,5),(7,3,4),(7,7,2)):test[row][col]=value
 expected=[row[:] for row in test]
 for row,col in ((4,3),(4,7),(7,3),(7,7)):expected[row][col]=0
 for row,col,value in ((9,9,6),(9,1,5),(2,9,4),(2,1,2)):expected[row][col]=value
 assert program(test)==expected

def test_arc_emits_upward_diagonals_from_signal_segment() -> None:
 source=[[0]*7 for _ in range(7)]
 source[-2]=[0,0,6,6,6,0,0]
 source[-1]=[6,6,4,4,4,6,6]
 target=[row[:] for row in source]
 target[-3][1]=4;target[-3][5]=4;target[-4][0]=4;target[-4][6]=4
 program=synthesize_arc([(source,target)])
 test=[[0]*9 for _ in range(9)]
 test[-2]=[0,0,0,8,8,8,0,0,0]
 test[-1]=[8,8,8,2,2,2,8,8,8]
 expected=[row[:] for row in test]
 for distance in range(1,4):expected[-2-distance][3-distance]=2;expected[-2-distance][5+distance]=2
 assert program(test)==expected

def test_arc_frames_component_boxes_and_fills_internal_gaps() -> None:
 source=[[0]*12 for _ in range(10)]
 for row,col in ((2,2),(2,3),(3,2),(3,3),(5,7),(5,8),(5,9),(6,7),(6,9),(7,7),(7,8),(7,9)):source[row][col]=6
 target=[row[:] for row in source]
 for top,bottom,left,right in ((2,3,2,3),(5,7,7,9)):
  for row in range(top-1,bottom+2):
   for col in range(left-1,right+2):
    if target[row][col]==0:target[row][col]=3 if row in (top-1,bottom+1) or col in (left-1,right+1) else 4
 program=synthesize_arc([(source,target)])
 test=[[8]*13 for _ in range(11)]
 for row,col in ((1,3),(1,4),(1,5),(2,3),(2,5),(3,3),(3,4),(3,5),(6,8),(6,9),(7,8),(7,9)):test[row][col]=2
 expected=[row[:] for row in test]
 for top,bottom,left,right in ((1,3,3,5),(6,7,8,9)):
  for row in range(top-1,bottom+2):
   for col in range(left-1,right+2):
    if expected[row][col]==8:expected[row][col]=3 if row in (top-1,bottom+1) or col in (left-1,right+1) else 4
 assert program(test)==expected

def test_arc_recovers_rectangular_zero_mask_from_mirror_symmetry() -> None:
 source=[[1,2,3,4,4,3,2,1],[5,6,7,8,8,7,6,5],[9,2,4,6,6,4,2,9],[9,2,4,6,6,4,2,9],[5,6,7,8,8,7,6,5],[1,2,3,4,4,3,2,1]]
 source[1][1]=0;source[1][2]=0;source[2][1]=0;source[2][2]=0
 program=synthesize_arc([(source,[[6,7],[2,4]])])
 test=[[3,5,7,9,9,7,5,3],[4,6,8,2,2,8,6,4],[1,3,5,7,7,5,3,1],[1,3,5,7,7,5,3,1],[4,6,8,2,2,8,6,4],[3,5,7,9,9,7,5,3]]
 for row in range(3,5):
  for col in range(5,7):test[row][col]=0
 assert program(test)==[[5,3],[8,6]]

def test_arc_marks_symmetric_difference_across_separator_panels() -> None:
 source=[[2,0,2],[0,2,0],[4,4,4],[2,2,0],[0,2,2]]
 program=synthesize_arc([(source,[[0,3,3],[0,0,3]])])
 test=[[5,0,5,7,0,5,5],[0,5,0,7,0,5,5],[5,5,0,7,5,0,0]]
 assert program(test)==[[3,3,0],[0,0,3],[0,3,0]]

def test_arc_recolors_components_by_three_size_ranks() -> None:
 source=[[0]*10 for _ in range(8)]
 for row,col in ((1,1),(1,2),(2,1),(2,2),(1,5),(1,6),(2,5),(5,2),(5,3)):source[row][col]=6
 target=[row[:] for row in source]
 for row,col in ((1,1),(1,2),(2,1),(2,2)):target[row][col]=1
 for row,col in ((1,5),(1,6),(2,5)):target[row][col]=2
 for row,col in ((5,2),(5,3)):target[row][col]=3
 program=synthesize_arc([(source,target)])
 test=[[8]*12 for _ in range(9)]
 for row,col in ((1,1),(1,2),(1,3),(2,1),(2,2),(1,7),(1,8),(2,7),(6,5)):test[row][col]=4
 expected=[row[:] for row in test]
 for row,col in ((1,1),(1,2),(1,3),(2,1),(2,2)):expected[row][col]=1
 for row,col in ((1,7),(1,8),(2,7)):expected[row][col]=2
 expected[6][5]=3
 assert program(test)==expected

def test_arc_unions_different_color_separator_panels() -> None:
 source=[[6,0,6],[0,6,0],[7,7,7],[0,2,2],[2,2,0]]
 program=synthesize_arc([(source,[[3,3,3],[3,3,0]])])
 test=[[5,0,8,4,4],[0,5,8,0,4],[5,0,8,4,0]]
 assert program(test)==[[3,3],[0,3],[3,0]]

def test_arc_expands_singletons_into_learned_directional_crosses() -> None:
 source=[[0]*7 for _ in range(6)]
 source[1][2]=6;source[4][5]=6
 target=[row[:] for row in source]
 for row,col in ((1,2),(4,5)):
  for dr,dc,color in ((-1,0,1),(1,0,2),(0,-1,3),(0,1,5)):target[row+dr][col+dc]=color
 program=synthesize_arc([(source,target)])
 test=[[8]*9 for _ in range(8)]
 for row,col in ((0,0),(3,4),(7,8)):test[row][col]=4
 expected=[row[:] for row in test]
 for row,col in ((0,0),(3,4),(7,8)):
  for dr,dc,color in ((-1,0,1),(1,0,2),(0,-1,3),(0,1,5)):
   if 0<=row+dr<8 and 0<=col+dc<9:expected[row+dr][col+dc]=color
 assert program(test)==expected

def test_arc_completes_rotational_checkerboard_orbits() -> None:
 source=[[0]*9 for _ in range(8)]
 full=[[(6 if row in (0,4) and col in (0,4) else 7 if (row,col) in ((0,2),(2,0),(2,4),(4,2)) else 4 if row%2 and col%2 else 9) if (row+col)%2==0 else 0 for col in range(5)] for row in range(5)]
 target=[row[:] for row in source]
 for row in range(5):
  for col in range(5):source[1+row][2+col]=full[row][col];target[1+row][2+col]=full[row][col]
 for row,col in ((0,4),(2,0),(1,3),(4,2)):source[1+row][2+col]=0
 program=synthesize_arc([(source,target)])
 test=[[8]*10 for _ in range(9)]
 expected=[row[:] for row in test]
 full_test=[[(2 if row in (0,4) and col in (0,4) else 5 if (row,col) in ((0,2),(2,0),(2,4),(4,2)) else 3 if row%2 and col%2 else 7) if (row+col)%2==0 else 8 for col in range(5)] for row in range(5)]
 for row in range(5):
  for col in range(5):test[2+row][1+col]=full_test[row][col];expected[2+row][1+col]=full_test[row][col]
 for row,col in ((0,0),(1,1),(2,4),(3,1)):test[2+row][1+col]=8
 assert program(test)==expected

def test_arc_denoises_majority_color_bands_on_learned_axis() -> None:
 target=[[1,1,2,2,2,3,3,3] for _ in range(6)]
 source=[row[:] for row in target]
 for row,col,value in ((0,0,4),(1,3,5),(2,6,1),(4,1,3),(5,5,2)):source[row][col]=value
 program=synthesize_arc([(source,target)])
 row_colors=[6,6,6,4,4,2,2,2]
 expected=[[color]*7 for color in row_colors]
 test=[row[:] for row in expected]
 for row,col,value in ((0,1,3),(1,5,4),(3,0,6),(5,6,5),(7,3,6)):test[row][col]=value
 assert program(test)==expected

def test_arc_color_band_denoiser_refuses_learned_recoloring() -> None:
 denoised=[[1,1,2,2,2,3,3,3] for _ in range(6)]
 source=[row[:] for row in denoised]
 for row,col,value in ((0,0,4),(1,3,5),(2,6,1),(4,1,3),(5,5,2)):source[row][col]=value
 recolored=[[{1:5,2:6,3:7}[cell] for cell in row] for row in denoised]
 try:synthesize_arc([(source,recolored)])
 except SolverError:pass
 else:raise AssertionError("color-preserving denoiser accepted a learned recoloring")

def test_arc_stamps_dense_templates_at_sparse_marker_patterns() -> None:
 template=[[8]*12 for _ in range(8)]
 template[1][1:4]=[1,2,1];template[2][1:4]=[1,1,1]
 template[4][7:10]=[1,3,1];template[5][7:10]=[1,1,1];template[6][7:10]=[1,3,1]
 query=[[0]*12 for _ in range(8)]
 query[2][5]=2;query[4][2]=3;query[6][2]=3;query[0][10]=7
 source=template+query
 target=[[0]*12 for _ in range(8)]
 target[2][4:7]=[1,2,1];target[3][4:7]=[1,1,1]
 target[4][1:4]=[1,3,1];target[5][1:4]=[1,1,1];target[6][1:4]=[1,3,1]
 program=synthesize_arc([(source,target)])
 test=[[4]*8+[6]*8 for _ in range(9)]
 test[1][8+2:8+4]=[5,5];test[2][8+2:8+4]=[7,5];test[3][8+2:8+4]=[5,5]
 test[5][8+1:8+5]=[5,7,5,5];test[6][8+1:8+5]=[5,5,5,7]
 test[3][1]=7;test[6][2]=7;test[7][4]=7;test[0][7]=1
 expected=[[4]*8 for _ in range(9)]
 expected[2][1:3]=[5,5];expected[3][1:3]=[7,5];expected[4][1:3]=[5,5]
 expected[6][1:5]=[5,7,5,5];expected[7][1:5]=[5,5,5,7]
 assert program(test)==expected

def test_arc_extracts_and_cross_completes_dense_rectangle() -> None:
 source=[[(row*3+col*5)%10 for col in range(13)] for row in range(10)]
 for row in range(2,8):
  for col in range(3,10):source[row][col]=6
 source[3][5]=2;source[6][8]=2
 target=[[2 if row in (1,4) or col in (2,5) else 6 for col in range(7)] for row in range(6)]
 program=synthesize_arc([(source,target)])
 test=[[(row*7+col*3)%10 for col in range(14)] for row in range(11)]
 for row in range(1,9):
  for col in range(5,11):test[row][col]=8
 test[2][9]=1;test[7][6]=1
 expected=[[1 if row in (1,6) or col in (1,4) else 8 for col in range(6)] for row in range(8)]
 assert program(test)==expected

def test_arc_bounces_corner_singleton_upward_between_walls() -> None:
 source=[[0]*3 for _ in range(7)];source[-1][0]=6
 target=[row[:] for row in source]
 col=0;direction=1
 for row in range(5,-1,-1):
  if not 0<=col+direction<3:direction*=-1
  col+=direction;target[row][col]=6
 program=synthesize_arc([(source,target)])
 test=[[8]*5 for _ in range(9)];test[-1][-1]=2
 expected=[row[:] for row in test]
 col=4;direction=-1
 for row in range(7,-1,-1):
  if not 0<=col+direction<5:direction*=-1
  col+=direction;expected[row][col]=2
 assert program(test)==expected

def test_arc_completes_sampled_concentric_square_lattice() -> None:
 source=[[0]*15 for _ in range(15)]
 source[1][1]=5;source[1][3]=2;source[3][1]=2;source[3][3]=7
 target=[row[:] for row in source]
 for distance,corner,edge in ((6,5,2),(4,7,0)):
  for row in range(7-distance,8+distance,2):
   for col in range(7-distance,8+distance,2):
    if row in (7-distance,7+distance) or col in (7-distance,7+distance):target[row][col]=corner if row in (7-distance,7+distance) and col in (7-distance,7+distance) else edge
 program=synthesize_arc([(source,target)])
 test=[[9]*19 for _ in range(19)]
 test[17][17]=1;test[17][15]=3;test[15][17]=3;test[3][3]=2;test[5][5]=4;test[5][7]=7
 expected=[row[:] for row in test]
 for distance,corner,edge in ((8,1,3),(6,2,9),(4,4,7)):
  for row in range(9-distance,10+distance,2):
   for col in range(9-distance,10+distance,2):
    if row in (9-distance,9+distance) or col in (9-distance,9+distance):expected[row][col]=corner if row in (9-distance,9+distance) and col in (9-distance,9+distance) else edge
 assert program(test)==expected

def test_arc_projects_markers_to_solid_bar_edges() -> None:
 source=[[0]*10 for _ in range(9)]
 source[3]=[6]*10;source[4]=[6]*10
 for row,col in ((0,2),(0,7),(2,7),(6,1),(8,1),(8,8)):source[row][col]=3
 target=[row[:] for row in source]
 for row,col in ((0,2),(0,7),(2,7),(6,1),(8,1),(8,8)):target[row][col]=0
 for row,col in ((2,2),(1,7),(2,7),(5,1),(6,1),(5,8)):target[row][col]=6
 program=synthesize_arc([(source,target)])
 test=[[8]*11 for _ in range(8)]
 for row in range(8):test[row][4]=2;test[row][5]=2
 for row,col in ((1,0),(1,2),(6,3),(2,7),(5,7),(5,10)):test[row][col]=7
 expected=[row[:] for row in test]
 for row,col in ((1,0),(1,2),(6,3),(2,7),(5,7),(5,10)):expected[row][col]=8
 for row,col in ((1,2),(1,3),(6,3),(2,6),(5,6),(5,7)):expected[row][col]=2
 assert program(test)==expected

def test_arc_shifts_bottom_rectangles_up_by_own_height() -> None:
 source=[[0]*12 for _ in range(10)]
 for row in range(7,10):source[row][1:3]=[6,6]
 for row in range(8,10):source[row][6:9]=[4,4,4]
 target=[[0]*12 for _ in range(10)]
 for row in range(4,7):target[row][1:3]=[6,6]
 for row in range(6,8):target[row][6:9]=[4,4,4]
 program=synthesize_arc([(source,target)])
 test=[[8]*14 for _ in range(12)]
 for row in range(8,12):test[row][2:5]=[3,3,3]
 test[-1][8:13]=[7]*5
 expected=[[8]*14 for _ in range(12)]
 for row in range(4,8):expected[row][2:5]=[3,3,3]
 expected[-2][8:13]=[7]*5
 assert program(test)==expected

def test_arc_extends_unique_center_color_along_both_diagonals() -> None:
 source=[[4]*5 for _ in range(5)];source[2][2]=1
 target=[row[:] for row in source]
 for index in range(5):target[index][index]=1;target[index][4-index]=1
 program=synthesize_arc([(source,target)])
 test=[[8]*9 for _ in range(9)];test[4][4]=2
 expected=[row[:] for row in test]
 for index in range(9):expected[index][index]=2;expected[index][8-index]=2
 assert program(test)==expected

def test_arc_reflects_diagonal_signal_once_off_solid_wall() -> None:
 source=[[0]*10 for _ in range(10)]
 for row in range(10):source[row][8]=2;source[row][9]=2
 source[8][1]=6;source[7][2]=6
 target=[row[:] for row in source]
 for row,col in ((6,3),(5,4),(4,5),(3,6),(2,7),(1,6),(0,5)):target[row][col]=3
 program=synthesize_arc([(source,target)])
 test=[[8]*10 for _ in range(10)]
 test[0]=[4]*10;test[1]=[4]*10
 test[8][8]=2;test[7][7]=2
 expected=[row[:] for row in test]
 for row,col in ((6,6),(5,5),(4,4),(3,3),(2,2),(3,1),(4,0)):expected[row][col]=3
 assert program(test)==expected

def test_arc_propagates_reflected_shape_tiles_from_color_seeds() -> None:
 source=[[0]*15 for _ in range(12)]
 mask={(0,0),(0,3),(1,0),(1,1),(1,2),(1,3),(2,2)}
 for row,col in mask:source[6+row][2+col]=2
 right_mask={(row,3-col) for row,col in mask}
 source[6+2][6+1]=4
 up_mask={(2-row,col) for row,col in right_mask}
 source[3+0][6+1]=7
 target=[row[:] for row in source]
 for row,col in right_mask:target[6+row][6+col]=4
 for row,col in up_mask:target[3+row][6+col]=7
 program=synthesize_arc([(source,target)])
 test=[[8]*18 for _ in range(14)]
 test_mask={(0,1),(1,0),(1,1),(1,2),(2,1)}
 for row,col in test_mask:test[5+row][7+col]=3
 down_mask={(2-row,col) for row,col in test_mask}
 test[8+0][7+1]=6
 left_mask={(row,2-col) for row,col in down_mask}
 test[8+1][4+0]=1
 expected=[row[:] for row in test]
 for row,col in down_mask:expected[8+row][7+col]=6
 for row,col in left_mask:expected[8+row][4+col]=1
 assert program(test)==expected

def test_arc_reflected_shape_tiles_do_not_consume_another_template_as_a_seed() -> None:
 source=[[0]*14 for _ in range(10)]
 source[3][1]=source[4][1]=source[5][1]=source[5][2]=2
 source[5][4]=6
 source[4][5]=source[5][6]=7
 expected=[row[:] for row in source]
 expected[3][4]=expected[4][4]=expected[5][3]=6
 assert _propagate_reflected_shape_tiles(source)==expected

def test_arc_substitutes_an_enlarged_motif_into_its_occupied_cells() -> None:
 motif=[[1,0,1],[0,1,0],[1,1,0]]
 source=[[0]*14 for _ in range(13)]
 for outer_row in range(3):
  for outer_col in range(3):
   if motif[outer_row][outer_col]:
    for row in range(3):
     for col in range(3):source[2+outer_row*3+row][3+outer_col*3+col]=5
 target=[[5 if motif[outer_row][outer_col] and motif[inner_row][inner_col] else 0 for outer_col in range(3) for inner_col in range(3)] for outer_row in range(3) for inner_row in range(3)]
 program=synthesize_arc([(source,target)])
 transfer_motif=[[1,0,1,1],[0,1,0,0],[1,1,0,1],[0,0,1,0]]
 transfer=[[8]*20 for _ in range(18)]
 for outer_row in range(4):
  for outer_col in range(4):
   if transfer_motif[outer_row][outer_col]:
    for row in range(4):
     for col in range(4):transfer[1+outer_row*4+row][2+outer_col*4+col]=3
 expected=[[3 if transfer_motif[outer_row][outer_col] and transfer_motif[inner_row][inner_col] else 8 for outer_col in range(4) for inner_col in range(4)] for outer_row in range(4) for inner_row in range(4)]
 assert program(transfer)==expected

def test_arc_advances_a_framed_marker_along_its_dotted_line() -> None:
 source=[[0]*13 for _ in range(7)]
 for col in (1,3,5,7,9,11):source[3][col]=3
 for row in range(2,5):
  for col in range(3):
   if (row,col)!=(3,1):source[row][col]=2
 target=[row[:] for row in source]
 for row in range(2,5):
  for col in range(3):
   if (row,col)!=(3,1):target[row][col]=0
 for row in range(2,5):
  for col in range(2,5):
   if (row,col)!=(3,3):target[row][col]=2
 program=synthesize_arc([(source,target)])
 transfer=[[8]*7 for _ in range(11)]
 for row in (0,2,4,6,8,10):transfer[row][3]=7
 for row in range(3,6):
  for col in range(2,5):
   if (row,col)!=(4,3):transfer[row][col]=4
 expected=[row[:] for row in transfer]
 for row in range(3,6):
  for col in range(2,5):
   if (row,col)!=(4,3):expected[row][col]=8
 for row in range(5,8):
  for col in range(2,5):
   if (row,col)!=(6,3):expected[row][col]=4
 assert program(transfer)==expected

def test_arc_overlays_halves_across_a_vertical_divider() -> None:
 source=[[0]*9 for _ in range(6)]
 for row in range(6):source[row][4]=5
 source[1][1]=2;source[2][3]=3;source[1][5]=4;source[3][8]=6
 target=[[0]*4 for _ in range(6)]
 target[1][1]=2;target[2][3]=3;target[1][3]=4;target[3][0]=6
 program=synthesize_arc([(source,target)])
 transfer=[[8]*7 for _ in range(5)]
 for row in range(5):transfer[row][3]=9
 transfer[0][0]=1;transfer[2][2]=4;transfer[1][4]=6;transfer[4][6]=2
 expected=[[8]*3 for _ in range(5)]
 expected[0][0]=1;expected[2][2]=4;expected[1][2]=6;expected[4][0]=2
 assert program(transfer)==expected

def test_arc_fills_blank_panels_with_successive_clockwise_rotations() -> None:
 panel=[[1,1,2],[4,1,2],[4,4,2]]
 source=[row+[5]+[0]*3+[5]+[0]*3 for row in panel]
 clockwise=lambda grid:[list(row) for row in zip(*grid[::-1])]
 first=clockwise(panel);second=clockwise(first)
 target=[panel[row]+[5]+first[row]+[5]+second[row] for row in range(3)]
 program=synthesize_arc([(source,target)])
 transfer_panel=[[1,1,2,3],[4,8,8,3],[4,8,6,6],[4,5,5,6]]
 transfer=[row+[7]+[8]*4+[7]+[8]*4+[7]+[8]*4 for row in transfer_panel]
 rotations=[transfer_panel]
 for _ in range(3):rotations.append(clockwise(rotations[-1]))
 expected=[[cell for index,panel in enumerate(rotations) for cell in (panel[row] if index==3 else panel[row]+[7])] for row in range(4)]
 assert program(transfer)==expected

def test_arc_grows_a_prefix_into_a_downward_staircase() -> None:
 source=[[3,3,0,0,0,0,0,0]]
 target=[[3 if col<2+row else 0 for col in range(8)] for row in range(4)]
 program=synthesize_arc([(source,target)])
 transfer=[[4,4,4,4,4,4,9,9,9,9]]
 expected=[[4 if col<min(10,6+row) else 9 for col in range(10)] for row in range(5)]
 assert program(transfer)==expected

def test_arc_fills_open_containers_from_their_seed_colors() -> None:
 source=[[0]*9 for _ in range(8)]
 for row in range(2,7):source[row][2]=source[row][6]=1
 for col in range(2,7):source[6][col]=1
 for col in (2,3,5,6):source[2][col]=1
 source[4][4]=3
 target=[row[:] for row in source]
 for col in range(2,7):target[1][col]=3
 target[2][4]=3
 for row in range(3,6):
  for col in range(3,6):target[row][col]=3
 program=synthesize_arc([(source,target)])
 transfer=[[8]*12 for _ in range(8)]
 for row in range(1,6):transfer[row][0]=transfer[row][6]=4
 for col in range(7):transfer[5][col]=4
 for col in (0,1,2,4,5,6):transfer[1][col]=4
 transfer[3][5]=6
 expected=[row[:] for row in transfer]
 for col in range(7):expected[0][col]=6
 expected[1][3]=6
 for row in range(2,5):
  for col in range(1,6):expected[row][col]=6
 assert program(transfer)==expected

def test_arc_replaces_gray_diagonal_wedges_with_parallel_lines() -> None:
 source=[[0]*10 for _ in range(10)]
 for index in range(10):source[index][index]=7
 for row,col in ((3,4),(3,5),(4,5)):source[row][col]=5
 target=[[7 if col-row in (0,4) else 0 for col in range(10)] for row in range(10)]
 program=synthesize_arc([(source,target)])
 transfer=[[8]*12 for _ in range(12)]
 for index in range(12):transfer[index][index]=4
 for row,col in ((1,2),(1,3),(1,4),(2,3),(2,4),(3,4),(7,6),(8,7),(8,6)):transfer[row][col]=5
 expected=[[4 if col-row in (-4,0,5) else 8 for col in range(12)] for row in range(12)]
 assert program(transfer)==expected

def test_arc_mirrors_an_upper_left_motif_across_a_removed_cross() -> None:
 source=[[0]*7 for _ in range(7)]
 for index in range(7):source[3][index]=source[index][3]=4
 source[0][0]=source[1][1]=source[1][2]=source[2][1]=2
 motif=[[4 if source[row][col]!=0 else 0 for col in range(3)] for row in range(3)]
 top=[row+row[::-1] for row in motif];target=top+[row[:] for row in top[::-1]]
 program=synthesize_arc([(source,target)])
 transfer=[[8]*9 for _ in range(9)]
 for index in range(9):transfer[4][index]=transfer[index][4]=6
 for row,col in ((0,2),(1,0),(1,1),(2,1),(3,3)):transfer[row][col]=3
 transfer_motif=[[6 if transfer[row][col]!=8 else 8 for col in range(4)] for row in range(4)]
 transfer_top=[row+row[::-1] for row in transfer_motif]
 expected=transfer_top+[row[:] for row in transfer_top[::-1]]
 assert program(transfer)==expected

def test_arc_fills_tapered_outline_spans() -> None:
 source=[[0]*10 for _ in range(8)]
 for row,left,right in ((1,1,8),(2,2,7),(3,3,6),(4,4,5),(5,4,5)):source[row][left]=source[row][right]=3
 target=[row[:] for row in source]
 for row,left,right in ((1,1,8),(2,2,7),(3,3,6),(4,4,5),(5,4,5)):
  for col in range(left,right+1):target[row][col]=3
 program=synthesize_arc([(source,target)])
 transfer=[[8]*12 for _ in range(9)]
 spans=((2,2,9),(3,3,8),(4,4,7),(5,5,6),(6,5,6))
 for row,left,right in spans:transfer[row][left]=transfer[row][right]=4
 expected=[row[:] for row in transfer]
 for row,left,right in spans:
  for col in range(left,right+1):expected[row][col]=4
 assert program(transfer)==expected

def test_arc_repairs_large_grids_from_vertical_periodicity() -> None:
 target=[[1+(row*3+col*2)%7 for col in range(23)] for row in range(23)]
 source=[row[:] for row in target]
 for row in range(2,9):
  for col in range(4,10):source[row][col]=0
 program=synthesize_arc([(source,target)])
 expected=[[1+(row*4+col*3)%8 for col in range(25)] for row in range(25)]
 transfer=[row[:] for row in expected]
 for row in range(3,12):
  for col in range(6,14):transfer[row][col]=0
 assert program(transfer)==expected

def test_arc_crops_guides_and_projects_markers_to_the_matching_edge() -> None:
 source=[[0]*11 for _ in range(9)]
 for col in range(11):source[1][col]=3;source[7][col]=6
 for row in range(9):source[row][2]=4;source[row][9]=8
 source[3][5]=6;source[5][7]=6
 target=[row[2:10] for row in source[1:8]]
 for row,col in ((2,3),(4,5)):
  for target_row in range(row,6):target[target_row][col]=6
 program=synthesize_arc([(source,target)])
 transfer=[[0]*12 for _ in range(10)]
 for col in range(12):transfer[2][col]=1;transfer[8][col]=7
 for row in range(10):transfer[row][1]=5;transfer[row][10]=2
 transfer[4][4]=5;transfer[6][8]=5
 expected=[row[1:11] for row in transfer[2:9]]
 for row,col in ((2,3),(4,7)):
  for target_col in range(1,col+1):expected[row][target_col]=5
 assert program(transfer)==expected

def test_arc_recolors_every_third_checker_column() -> None:
 source=[[4 if col%2==0 else 0 for col in range(10)],[4]*10,[0 if col%2==0 else 4 for col in range(10)]]
 target=[[6 if value==4 and col%3==0 else value for col,value in enumerate(row)] for row in source]
 program=synthesize_arc([(source,target)])
 transfer=[[0 if col%2==0 else 4 for col in range(17)],[4]*17,[4 if col%2==0 else 0 for col in range(17)]]
 expected=[[6 if value==4 and col%3==0 else value for col,value in enumerate(row)] for row in transfer]
 assert program(transfer)==expected

def test_arc_slides_a_stemmed_rectangle_to_its_reference() -> None:
 source=[[0]*14 for _ in range(17)]
 for row in range(1,4):source[row][1:8]=[4]*7
 for row in range(8,11):source[row][2:6]=[5]*4
 for row in range(4,8):source[row][3]=5
 target=[row[:] for row in source]
 for row in range(4,11):
  for col in range(2,6):target[row][col]=0
 for row in range(4,7):target[row][2:6]=[5]*4
 program=synthesize_arc([(source,target)])
 transfer=[[8]*17 for _ in range(12)]
 for row in range(3,11):transfer[row][1:6]=[3]*5
 for row in range(4,7):transfer[row][11:14]=[7]*3
 transfer[4][6:11]=[7]*5
 expected=[row[:] for row in transfer]
 expected[4][6:14]=[8]*8
 expected[5][11:14]=[8]*3;expected[6][11:14]=[8]*3
 for row in range(4,7):expected[row][6:9]=[7]*3
 assert program(transfer)==expected

def test_arc_frames_color_two_dominoes_with_three() -> None:
 source=[[0]*12 for _ in range(10)]
 for row,col in ((2,4),(3,4),(0,8),(0,9),(7,0),(8,0),(6,6)):source[row][col]=2
 target=[row[:] for row in source]
 for cells in (((2,4),(3,4)),((0,8),(0,9)),((7,0),(8,0))):
  rows,cols=zip(*cells);top,bottom=min(rows)-1,max(rows)+1;left,right=min(cols)-1,max(cols)+1
  for row in range(max(0,top),min(9,bottom)+1):
   for col in range(max(0,left),min(11,right)+1):
    if (row in (top,bottom) or col in (left,right)) and target[row][col]==0:target[row][col]=3
 program=synthesize_arc([(source,target)])
 transfer=[[0]*15 for _ in range(12)]
 for row,col in ((4,7),(4,8),(9,13),(10,13),(1,1),(3,3)):transfer[row][col]=2
 expected=[row[:] for row in transfer]
 for cells in (((4,7),(4,8)),((9,13),(10,13))):
  rows,cols=zip(*cells);top,bottom=min(rows)-1,max(rows)+1;left,right=min(cols)-1,max(cols)+1
  for row in range(max(0,top),min(11,bottom)+1):
   for col in range(max(0,left),min(14,right)+1):
    if (row in (top,bottom) or col in (left,right)) and expected[row][col]==0:expected[row][col]=3
 assert program(transfer)==expected

def test_arc_labels_eight_mask_cells_by_outer_corner_quadrants() -> None:
 source=[[0]*6 for _ in range(6)]
 source[0][0]=9;source[0][5]=4;source[5][0]=2;source[5][5]=3
 for index in range(6):source[1][index]=source[4][index]=source[index][1]=source[index][4]=1
 source[2][2]=source[2][3]=source[3][2]=8
 target=[[9,4],[2,0]]
 program=synthesize_arc([(source,target)])
 transfer=[[0]*10 for _ in range(10)]
 transfer[0][0]=3;transfer[0][9]=4;transfer[9][0]=7;transfer[9][9]=5
 for index in range(10):transfer[1][index]=transfer[8][index]=transfer[index][1]=transfer[index][8]=1
 mask={(0,0),(0,4),(1,2),(2,1),(2,5),(3,0),(3,3),(4,4),(5,2),(5,5)}
 for row,col in mask:transfer[2+row][2+col]=8
 labels=((3,4),(7,5))
 expected=[[labels[row>=3][col>=3] if (row,col) in mask else 0 for col in range(6)] for row in range(6)]
 assert program(transfer)==expected

def test_arc_recovers_color_four_damage_from_reflection_orbits() -> None:
 target=[[1+(min(row,9-row)*3+min(col,11-col))%3 for col in range(12)] for row in range(10)]
 source=[row[:] for row in target]
 for row,col in ((1,2),(8,2),(1,9),(4,5),(4,6)):source[row][col]=4
 program=synthesize_arc([(source,target)])
 expected=[[5+(min(row,11-row)+min(col,13-col)*2)%4 for col in range(14)] for row in range(12)]
 transfer=[row[:] for row in expected]
 for row,col in ((0,3),(11,3),(2,10),(9,10),(5,6),(6,7)):transfer[row][col]=4
 assert program(transfer)==expected

def test_arc_marks_bottom_centers_of_pi_glyphs() -> None:
 source=[[0]*9 for _ in range(6)]
 for row,col in ((0,1),(0,2),(0,3),(1,1),(1,3),(2,5),(2,6),(2,7),(3,5),(3,7)):source[row][col]=6
 target=[row[:] for row in source];target[-1][2]=target[-1][6]=4
 program=synthesize_arc([(source,target)])
 transfer=[[0]*14 for _ in range(9)]
 for color,top,left in ((2,1,0),(7,3,5),(8,0,10)):
  for row,col in ((0,0),(0,1),(0,2),(1,0),(1,2)):transfer[top+row][left+col]=color
 expected=[row[:] for row in transfer]
 for col in (1,6,11):expected[-1][col]=4
 assert program(transfer)==expected

def test_arc_emits_nonzero_count_as_a_colored_row() -> None:
 source=[[0,2,0],[2,0,0],[0,2,0]]
 program=synthesize_arc([(source,[[2,2,2]])])
 transfer=[[0]*6 for _ in range(4)]
 for row,col in ((0,0),(0,4),(1,2),(2,1),(2,5),(3,3),(3,4)):transfer[row][col]=7
 assert program(transfer)==[[7]*7]

def test_arc_tiles_a_motif_at_its_modal_color_cells() -> None:
 source=[[3,8,7],[9,3,8],[7,9,3]]
 target=[[source[inner_row][inner_col] if source[outer_row][outer_col]==3 else 0 for outer_col in range(3) for inner_col in range(3)] for outer_row in range(3) for inner_row in range(3)]
 program=synthesize_arc([(source,target)])
 transfer=[[5,1,5,2],[3,5,4,5],[5,6,7,8],[9,5,5,1]]
 expected=[[transfer[inner_row][inner_col] if transfer[outer_row][outer_col]==5 else 0 for outer_col in range(4) for inner_col in range(4)] for outer_row in range(4) for inner_row in range(4)]
 assert program(transfer)==expected

def test_arc_emits_parity_stripes_above_a_shifted_marker() -> None:
 source=[[0]*5 for _ in range(6)];source[2][2]=6
 target=[[4 if row<=2 and col%2==0 else 0 for col in range(5)] for row in range(6)];target[3][2]=6
 program=synthesize_arc([(source,target)])
 transfer=[[0]*10 for _ in range(9)];transfer[4][7]=3
 expected=[[4 if row<=4 and col%2==1 else 0 for col in range(10)] for row in range(9)];expected[5][7]=3
 assert program(transfer)==expected

def test_arc_expands_plus_glyphs_to_axis_diagonal_stars() -> None:
 source=[[0]*12 for _ in range(12)]
 for row,col,value in ((2,2,7),(3,1,7),(3,2,2),(3,3,7),(4,2,7),(7,9,8),(8,8,8),(8,9,6),(8,10,8),(9,9,8)):source[row][col]=value
 target=[row[:] for row in source]
 for row,col,center,arm in ((3,2,2,7),(8,9,6,8)):
  for distance in (1,2):
   for dr,dc in ((-distance,0),(distance,0),(0,-distance),(0,distance)):target[row+dr][col+dc]=arm
   for dr in (-distance,distance):
    for dc in (-distance,distance):target[row+dr][col+dc]=center
 program=synthesize_arc([(source,target)])
 transfer=[[0]*14 for _ in range(13)]
 for row,col,center,arm in ((2,10,5,3),(9,2,7,6)):
  transfer[row][col]=center
  for dr,dc in ((-1,0),(1,0),(0,-1),(0,1)):transfer[row+dr][col+dc]=arm
 expected=[row[:] for row in transfer]
 for row,col,center,arm in ((2,10,5,3),(9,2,7,6)):
  for distance in (1,2):
   for dr,dc in ((-distance,0),(distance,0),(0,-distance),(0,distance)):expected[row+dr][col+dc]=arm
   for dr in (-distance,distance):
    for dc in (-distance,distance):expected[row+dr][col+dc]=center
 assert program(transfer)==expected

def test_arc_extends_two_by_two_blocks_by_their_color_count() -> None:
 source=[[0]*10 for _ in range(10)]
 for row,values in ((2,(9,9)),(3,(6,6))):source[row][1:3]=values
 for row,values in ((5,(8,4)),(6,(7,7))):source[row][5:7]=values
 target=[row[:] for row in source]
 for row in range(4,6):target[row][1:3]=[3,3]
 for row in range(7,10):target[row][5:7]=[3,3]
 program=synthesize_arc([(source,target)])
 transfer=[[0]*14 for _ in range(13)]
 for top,left,values in ((1,1,((2,2),(3,2))),(2,7,((1,4),(6,8))),(5,4,((7,5),(9,7)))):
  for offset,row_values in enumerate(values):transfer[top+offset][left:left+2]=list(row_values)
 expected=[row[:] for row in transfer]
 for bottom,left,count in ((2,1,2),(3,7,4),(6,4,3)):
  for row in range(bottom+1,bottom+1+count):expected[row][left:left+2]=[3,3]
 assert program(transfer)==expected

def test_arc_extracts_top_left_rotational_quadrant() -> None:
 motif=[[1,0,0],[0,3,6],[0,5,2]]
 clockwise=lambda value:[list(row) for row in zip(*value[::-1])]
 rotations=[motif]
 for _ in range(3):rotations.append(clockwise(rotations[-1]))
 assembly=[rotations[0][row]+rotations[1][row] for row in range(3)]+[rotations[3][row]+rotations[2][row] for row in range(3)]
 source=[[0]*10 for _ in range(10)]
 for row in range(6):source[2+row][1:7]=assembly[row]
 program=synthesize_arc([(source,motif)])
 transfer_motif=[[7,0,2,1],[0,4,0,5],[6,0,3,0],[8,2,0,9]]
 rotations=[transfer_motif]
 for _ in range(3):rotations.append(clockwise(rotations[-1]))
 transfer_assembly=[rotations[0][row]+rotations[1][row] for row in range(4)]+[rotations[3][row]+rotations[2][row] for row in range(4)]
 transfer=[[0]*12 for _ in range(12)]
 for row in range(8):transfer[1+row][3:11]=transfer_assembly[row]
 assert program(transfer)==transfer_motif

def test_arc_recolors_singleton_twos_to_one() -> None:
 source=[[0,2,2,0],[0,2,0,2],[2,0,0,0],[0,0,2,2]]
 target=[[0,2,2,0],[0,2,0,1],[1,0,0,0],[0,0,2,2]]
 program=synthesize_arc([(source,target)])
 transfer=[[0]*7 for _ in range(6)]
 for row,col in ((0,0),(0,1),(1,1),(0,5),(2,3),(3,2),(4,2),(5,5),(5,6)):transfer[row][col]=2
 expected=[row[:] for row in transfer]
 expected[0][5]=expected[2][3]=1
 assert program(transfer)==expected

def test_arc_compresses_ragged_bands_to_their_ordered_palette() -> None:
 source=[[2]*7 for _ in range(3)]+[[8]*7 for _ in range(3)]+[[5]*7 for _ in range(3)]
 horizontal=[[6]*3+[4]*4+[9]*3 for _ in range(8)]
 program=synthesize_arc([(source,[[2],[8],[5]]),(horizontal,[[6,4,9]])])
 transfer=[[3]*3+[2]*3+[1]*3+[8]*3 for _ in range(10)]
 transfer[1][2]=2;transfer[4][5]=1;transfer[7][8]=8
 assert program(transfer)==[[3,2,1,8]]

def test_arc_fills_interiors_of_four_corner_rectangles_with_two() -> None:
 source=[[0]*10 for _ in range(10)]
 for row,col in [(1,1),(1,6),(6,1),(6,6)]: source[row][col]=4
 expected=[row[:] for row in source]
 for row in range(2,6):
  for col in range(2,6): expected[row][col]=2
 program=synthesize_arc([(source,expected)])
 transfer=[[0]*10 for _ in range(10)]
 for row,col in [(0,5),(0,9),(4,5),(4,9),(5,0),(5,3),(8,0),(8,3)]: transfer[row][col]=4
 wanted=[row[:] for row in transfer]
 for row in range(1,4):
  for col in range(6,9): wanted[row][col]=2
 for row in range(6,8):
  for col in range(1,3): wanted[row][col]=2
 assert program(transfer)==wanted

def test_arc_decorates_opposite_color_corner_markers_and_connects_them() -> None:
 source=[[0]*14 for _ in range(14)]
 for row,col,color in [(2,1,2),(2,6,3),(8,1,3),(8,6,2)]: source[row][col]=color
 expected=_decorate_opposite_color_corner_markers(source)
 program=synthesize_arc([(source,expected)])
 transfer=[[0]*18 for _ in range(17)]
 for row,col,color in [(4,2,4),(4,12,1),(15,2,1),(15,12,4)]: transfer[row][col]=color
 wanted=_decorate_opposite_color_corner_markers(transfer)
 assert program(transfer)==wanted
 assert [wanted[4][col] for col in range(4,11)]==[5,0,5,0,5,0,5]
 assert [wanted[row][2] for row in range(6,14)]==[5,0,5,0,0,5,0,5]

def test_arc_classifies_whether_eight_connects_two_two_by_two_blocks() -> None:
 positive=[[0]*8 for _ in range(6)]
 negative=[[0]*8 for _ in range(6)]
 for grid in (positive,negative):
  for row,col in [(1,0),(1,1),(2,0),(2,1),(3,6),(3,7),(4,6),(4,7)]: grid[row][col]=2
 for row,col in [(2,2),(2,3),(2,4),(2,5),(3,5)]: positive[row][col]=8
 for row,col in [(0,1),(0,2),(4,4),(4,5)]: negative[row][col]=8
 program=synthesize_arc([(positive,[[8]]),(negative,[[0]])])
 transfer=[[2,2,8,8,0,8],[2,2,0,8,0,0],[8,8,0,0,0,8],[0,8,8,8,0,0],[8,0,8,0,0,8],[0,0,8,2,2,0],[8,0,0,2,2,0],[0,8,0,0,0,8]]
 assert program(transfer)==[[8]]

def test_arc_encodes_two_by_two_block_count_along_a_three_by_three_x() -> None:
 one=[[2,2,0],[2,2,0],[0,0,0]]
 two=[[0]*6 for _ in range(6)]
 for row,col in [(0,0),(0,1),(1,0),(1,1),(4,3),(4,4),(5,3),(5,4)]: two[row][col]=2
 program=synthesize_arc([(one,[[1,0,0],[0,0,0],[0,0,0]]),(two,[[1,0,1],[0,0,0],[0,0,0]])])
 transfer=[[0,0,0,2,2,0],[2,2,0,2,2,0],[2,2,0,0,0,0],[0,0,2,2,0,0],[0,0,2,2,0,0],[0,0,0,0,0,0]]
 assert program(transfer)==[[1,0,1],[0,1,0],[0,0,0]]

def test_arc_hollows_each_solid_monochrome_rectangle() -> None:
 source=[[0]*7 for _ in range(8)]
 for row in range(1,5):
  for col in range(1,6): source[row][col]=2
 expected=[row[:] for row in source]
 for row in range(2,4):
  for col in range(2,5): expected[row][col]=0
 program=synthesize_arc([(source,expected)])
 transfer=[[0]*12 for _ in range(10)]
 for top,bottom,left,right,color in [(1,3,1,6,8),(5,9,2,7,4),(4,8,9,11,3)]:
  for row in range(top,bottom+1):
   for col in range(left,right+1): transfer[row][col]=color
 wanted=[row[:] for row in transfer]
 for top,bottom,left,right in [(1,3,1,6),(5,9,2,7),(4,8,9,11)]:
  for row in range(top+1,bottom):
   for col in range(left+1,right): wanted[row][col]=0
 assert program(transfer)==wanted

def test_arc_extracts_the_panel_with_the_most_twos() -> None:
 source=[[0]*13 for _ in range(9)]
 for row in range(1,4):
  for col in range(1,5): source[row][col]=1
 for row in range(4,8):
  for col in range(7,12): source[row][col]=1
 source[1][2]=source[3][4]=2
 source[4][8]=source[6][10]=source[7][7]=2
 target=[row[7:12] for row in source[4:8]]
 program=synthesize_arc([(source,target)])
 transfer=[[0]*14 for _ in range(12)]
 for top,bottom,left,right in [(1,7,1,4),(1,4,8,12),(7,11,7,13)]:
  for row in range(top,bottom+1):
   for col in range(left,right+1): transfer[row][col]=1
 for row,col in [(2,2),(6,3),(1,9),(3,11),(7,8),(8,10),(9,12),(11,7)]: transfer[row][col]=2
 assert program(transfer)==[row[7:14] for row in transfer[7:12]]

def test_arc_extends_zero_defects_across_color_bands() -> None:
 horizontal=[[3]*10 for _ in range(3)]+[[4]*10 for _ in range(5)]
 horizontal[1][2]=horizontal[5][7]=0
 horizontal_out=[row[:] for row in horizontal]
 for row in range(3): horizontal_out[row][2]=0
 for row in range(3,8): horizontal_out[row][7]=0
 vertical=[[2]*4+[1]*5 for _ in range(8)]
 vertical[2][1]=vertical[6][7]=0
 vertical_out=[row[:] for row in vertical]
 for col in range(4): vertical_out[2][col]=0
 for col in range(4,9): vertical_out[6][col]=0
 program=synthesize_arc([(horizontal,horizontal_out),(vertical,vertical_out)])
 transfer=[[8]*15 for _ in range(4)]+[[1]*15 for _ in range(4)]+[[4]*15 for _ in range(5)]+[[2]*15 for _ in range(4)]
 for row,col in [(0,4),(2,12),(6,6),(10,10),(15,1)]: transfer[row][col]=0
 wanted=[row[:] for row in transfer]
 for top,bottom,cols in [(0,3,{4,12}),(4,7,{6}),(8,12,{10}),(13,16,{1})]:
  for row in range(top,bottom+1):
   for col in cols: wanted[row][col]=0
 assert program(transfer)==wanted

def test_arc_paints_five_masks_from_the_row_legend() -> None:
 source=[[0,0,0,0,0],[1,0,5,5,0],[2,0,5,0,5],[1,0,0,5,5]]
 expected=[[0,0,0,0,0],[1,0,1,1,0],[2,0,2,0,2],[1,0,0,1,1]]
 program=synthesize_arc([(source,expected)])
 transfer=[[1,0,5,5,0,0],[8,0,5,0,5,0],[7,0,0,5,5,5],[8,0,5,5,5,0]]
 wanted=[[1,0,1,1,0,0],[8,0,8,0,8,0],[7,0,0,7,7,7],[8,0,8,8,8,0]]
 assert program(transfer)==wanted

def test_arc_fills_only_enclosed_square_zero_holes_with_two() -> None:
 source=[[0]*15 for _ in range(8)]
 for top,bottom,left,right in [(1,5,0,4),(1,4,8,13)]:
  for col in range(left,right+1): source[top][col]=source[bottom][col]=5
  for row in range(top,bottom+1): source[row][left]=source[row][right]=5
 expected=[row[:] for row in source]
 for row in range(2,5):
  for col in range(1,4): expected[row][col]=2
 program=synthesize_arc([(source,expected)])
 transfer=[[0]*12 for _ in range(12)]
 for top,bottom,left,right in [(1,5,0,4),(1,5,7,10),(8,11,2,7)]:
  for col in range(left,right+1): transfer[top][col]=transfer[bottom][col]=5
  for row in range(top,bottom+1): transfer[row][left]=transfer[row][right]=5
 transfer[2][8]=5
 wanted=[row[:] for row in transfer]
 for row in range(2,5):
  for col in range(1,4): wanted[row][col]=2
 assert program(transfer)==wanted

def test_arc_frames_singletons_using_their_fixed_color_code() -> None:
 source=[[0]*12 for _ in range(12)]
 for row,col,color in [(4,5,8),(5,1,3),(6,8,2)]: source[row][col]=color
 expected=[row[:] for row in source]
 for row,col,color,border in [(4,5,8,4),(5,1,3,6),(6,8,2,1)]:
  for target_row in range(row-1,row+2):
   for target_col in range(col-1,col+2): expected[target_row][target_col]=color if (target_row,target_col)==(row,col) else border
 program=synthesize_arc([(source,expected)])
 transfer=[[0]*16 for _ in range(16)]
 for row,col,color in [(1,1,3),(10,13,2),(14,2,8)]: transfer[row][col]=color
 wanted=[row[:] for row in transfer]
 for row,col,color,border in [(1,1,3,6),(10,13,2,1),(14,2,8,4)]:
  for target_row in range(row-1,row+2):
   for target_col in range(col-1,col+2): wanted[target_row][target_col]=color if (target_row,target_col)==(row,col) else border
 assert program(transfer)==wanted

def test_arc_recolors_all_shapes_matching_a_closed_frame_exemplar() -> None:
 source=[[0]*16 for _ in range(16)]
 for col in range(1,8): source[1][col]=source[7][col]=5
 for row in range(1,8): source[row][1]=source[row][7]=5
 for row,col in [(3,4),(4,3),(4,4),(4,5),(5,4)]: source[row][col]=2
 for center_row,center_col in [(4,12),(11,3)]:
  for row,col in [(center_row-1,center_col),(center_row,center_col-1),(center_row,center_col),(center_row,center_col+1),(center_row+1,center_col)]: source[row][col]=1
 for col in range(10,14): source[12][col]=1
 expected=[row[:] for row in source]
 for row,values in enumerate(expected):
  for col,value in enumerate(values):
   if value==1 and (row,col) not in {(12,10),(12,11),(12,12),(12,13)}: expected[row][col]=2
 program=synthesize_arc([(source,expected)])
 assert program(source)==expected

def test_arc_connects_overlapping_rectangle_rows_with_nine() -> None:
 source=[[0]*10 for _ in range(10)]
 for top,bottom,left,right in [(2,4,0,2),(3,7,7,8),(6,9,3,4)]:
  for row in range(top,bottom+1):
   for col in range(left,right+1): source[row][col]=2
 expected=[row[:] for row in source]
 for row in range(3,5):
  for col in range(3,7): expected[row][col]=9
 for row in range(6,8):
  for col in range(5,7): expected[row][col]=9
 program=synthesize_arc([(source,expected)])
 transfer=[[0]*10 for _ in range(10)]
 for top,bottom,left,right in [(0,1,0,2),(1,3,6,9),(3,7,1,3),(5,6,5,8)]:
  for row in range(top,bottom+1):
   for col in range(left,right+1): transfer[row][col]=2
 wanted=[row[:] for row in transfer]
 for row in [1]:
  for col in range(3,6): wanted[row][col]=9
 for row in [3]:
  for col in range(4,6): wanted[row][col]=9
 for row in [5,6]: wanted[row][4]=9
 assert program(transfer)==wanted

def test_arc_labels_two_solid_rectangle_interiors_by_area() -> None:
 source=[[0]*10 for _ in range(10)]
 for top,bottom,left,right in [(1,4,1,4),(6,9,3,8)]:
  for row in range(top,bottom+1):
   for col in range(left,right+1): source[row][col]=4
 expected=[row[:] for row in source]
 for row in range(2,4):
  for col in range(2,4): expected[row][col]=1
 for row in range(7,9):
  for col in range(4,8): expected[row][col]=2
 program=synthesize_arc([(source,expected)])
 transfer=[[0]*10 for _ in range(10)]
 for top,bottom,left,right in [(0,5,0,5),(7,9,4,9)]:
  for row in range(top,bottom+1):
   for col in range(left,right+1): transfer[row][col]=4
 wanted=[row[:] for row in transfer]
 for row in range(1,5):
  for col in range(1,5): wanted[row][col]=2
 for col in range(5,9): wanted[8][col]=1
 assert program(transfer)==wanted

def test_arc_shifts_the_whole_foreground_down_one_row() -> None:
 source=[[0,1,0],[1,1,0],[0,0,0]]
 expected=[[0,0,0],[0,1,0],[1,1,0]]
 program=synthesize_arc([(source,expected),([[0,2,2],[0,0,2],[0,0,0]],[[0,0,0],[0,2,2],[0,0,2]])])
 assert program([[0,0,0],[0,1,0],[0,0,0]])==[[0,0,0],[0,0,0],[0,1,0]]

def test_arc_mirrors_a_tile_to_double_both_dimensions() -> None:
 source=[[5,3,4],[3,4,5],[3,4,4]]
 expected=[[5,3,4,4,3,5],[3,4,5,5,4,3],[3,4,4,4,4,3],[3,4,4,4,4,3],[3,4,5,5,4,3],[5,3,4,4,3,5]]
 program=synthesize_arc([(source,expected)])
 transfer=[[1,6,6],[5,2,2],[2,2,2]]
 assert program(transfer)==[[1,6,6,6,6,1],[5,2,2,2,2,5],[2,2,2,2,2,2],[2,2,2,2,2,2],[5,2,2,2,2,5],[1,6,6,6,6,1]]

def test_arc_draws_lines_between_matching_boundary_markers() -> None:
 cross=[[0]*9 for _ in range(7)]
 for row,col in [(0,3),(4,0),(4,8),(6,3)]: cross[row][col]=6
 cross[1][1]=cross[5][7]=2
 cross_out=[[0]*9 for _ in range(7)]
 cross_out[4]=[6]*9
 for row in range(7): cross_out[row][3]=6
 stripes=[[0]*8 for _ in range(6)]
 for row,col in [(1,0),(1,7),(4,0),(4,7)]: stripes[row][col]=3
 stripes[2][2]=stripes[3][5]=5
 stripes_out=[[0]*8 for _ in range(6)]
 stripes_out[1]=stripes_out[4]=[3]*8
 program=synthesize_arc([(cross,cross_out),(stripes,stripes_out)])
 transfer=[[0]*19 for _ in range(16)]
 for row,col in [(0,3),(5,0),(5,18),(15,3)]: transfer[row][col]=6
 transfer[1][6]=transfer[7][12]=transfer[14][13]=8
 wanted=[[0]*19 for _ in range(16)]
 wanted[5]=[6]*19
 for row in range(16): wanted[row][3]=6
 assert program(transfer)==wanted

def test_arc_isolates_the_unique_color_singleton_in_a_two_frame() -> None:
 source=[[0]*10 for _ in range(10)]
 for row,col,color in [(0,3,1),(1,7,1),(2,0,2),(2,5,2),(4,2,8),(5,8,8),(6,1,4),(8,8,3),(9,7,3)]: source[row][col]=color
 expected=[[0]*10 for _ in range(10)]
 for row in range(5,8):
  for col in range(0,3): expected[row][col]=4 if (row,col)==(6,1) else 2
 program=synthesize_arc([(source,expected)])
 transfer=[[0]*10 for _ in range(10)]
 for row,col,color in [(0,4,2),(1,6,2),(8,9,2),(2,6,3),(3,4,3),(8,2,3),(6,5,9)]: transfer[row][col]=color
 wanted=[[0]*10 for _ in range(10)]
 for row in range(5,8):
  for col in range(4,7): wanted[row][col]=9 if (row,col)==(6,5) else 2
 assert program(transfer)==wanted

def test_arc_crops_a_panel_and_flips_it_horizontally() -> None:
 source=[[0]*10 for _ in range(8)]
 panel=[[4,4,4,4,4],[4,1,1,4,4],[4,4,1,1,4],[4,4,1,4,4]]
 for row,values in enumerate(panel,2): source[row][3:8]=values
 expected=[list(reversed(row)) for row in panel]
 program=synthesize_arc([(source,expected)])
 transfer=[[0]*12 for _ in range(10)]
 transfer_panel=[[1,1,1,8,1,1],[1,1,1,1,8,8],[8,8,8,1,1,1],[1,1,8,8,8,1]]
 for row,values in enumerate(transfer_panel,4): transfer[row][2:8]=values
 assert program(transfer)==[list(reversed(row)) for row in transfer_panel]

def test_arc_marks_every_cell_in_an_all_zero_two_by_two_window() -> None:
 source=[[5,5,5,5,5,5],[5,0,0,5,0,5],[5,0,0,5,0,5],[5,5,5,5,0,5],[5,0,0,5,5,5],[5,0,0,5,5,5]]
 expected=[[5,5,5,5,5,5],[5,2,2,5,0,5],[5,2,2,5,0,5],[5,5,5,5,0,5],[5,2,2,5,5,5],[5,2,2,5,5,5]]
 program=synthesize_arc([(source,expected)])
 transfer=[[5,0,0,5,5],[5,0,0,5,0],[5,0,0,5,0],[5,5,5,5,0],[0,0,5,5,5]]
 wanted=[[5,2,2,5,5],[5,2,2,5,0],[5,2,2,5,0],[5,5,5,5,0],[0,0,5,5,5]]
 assert program(transfer)==wanted

def test_arc_recolors_only_closed_rectangular_one_frames_to_three() -> None:
 source=[[0]*12 for _ in range(10)]
 for top,bottom,left,right in [(1,3,1,4),(5,8,6,10)]:
  for col in range(left,right+1): source[top][col]=source[bottom][col]=1
  for row in range(top,bottom+1): source[row][left]=source[row][right]=1
 source[1][8:11]=[1,1,1]
 source[2][8]=source[3][8]=source[3][10]=1
 expected=[row[:] for row in source]
 for top,bottom,left,right in [(1,3,1,4),(5,8,6,10)]:
  for row in range(top,bottom+1):
   for col in range(left,right+1):
    if row in (top,bottom) or col in (left,right): expected[row][col]=3
 program=synthesize_arc([(source,expected)])
 transfer=[[0]*13 for _ in range(12)]
 for top,bottom,left,right in [(0,2,0,4),(6,10,5,11)]:
  for col in range(left,right+1): transfer[top][col]=transfer[bottom][col]=1
  for row in range(top,bottom+1): transfer[row][left]=transfer[row][right]=1
 for row,col in [(1,8),(2,8),(3,8),(3,9),(3,10),(4,10)]: transfer[row][col]=1
 wanted=[row[:] for row in transfer]
 for top,bottom,left,right in [(0,2,0,4),(6,10,5,11)]:
  for row in range(top,bottom+1):
   for col in range(left,right+1):
    if row in (top,bottom) or col in (left,right): wanted[row][col]=3
 assert program(transfer)==wanted

def test_arc_scales_each_cell_by_the_distinct_foreground_color_count() -> None:
 two_colors=[[6,7,0],[0,6,6],[0,0,0]]
 two_scaled=[[cell for cell in row for _ in range(2)] for row in two_colors for _ in range(2)]
 three_colors=[[3,2,0],[0,7,3],[0,0,0]]
 three_scaled=[[cell for cell in row for _ in range(3)] for row in three_colors for _ in range(3)]
 program=synthesize_arc([(two_colors,two_scaled),(three_colors,three_scaled)])
 transfer=[[0,1,0],[0,8,7],[9,9,0]]
 wanted=[[cell for cell in row for _ in range(4)] for row in transfer for _ in range(4)]
 assert program(transfer)==wanted

def test_arc_classifies_three_glyphs_by_path_topology() -> None:
 source=[[0]*12 for _ in range(10)]
 for col in range(0,3): source[0][col]=3
 source[1][2]=source[2][2]=3
 for col in range(6,10): source[0][col]=3
 for row in range(1,4): source[row][6]=source[row][9]=3
 for col in range(1,6): source[6][col]=3
 for row in range(7,9): source[row][3]=3
 for col in range(3,7): source[8][col]=3
 expected=[row[:] for row in source]
 for row,values in enumerate(expected):
  for col,value in enumerate(values):
   if value==3: expected[row][col]=1 if row<=2 and col<=2 else 6 if row<=3 else 2
 program=synthesize_arc([(source,expected)])
 transfer=[[0]*14 for _ in range(12)]
 for row in range(0,3): transfer[row][1]=transfer[row][4]=3
 for col in range(1,5): transfer[2][col]=3
 for row in range(0,4): transfer[row][9]=3
 for col in range(9,13): transfer[2][col]=3
 for row in range(3,5): transfer[row][12]=3
 for col in range(1,7): transfer[8][col]=3
 for row in range(9,11): transfer[row][6]=3
 wanted=[row[:] for row in transfer]
 for row,values in enumerate(wanted):
  for col,value in enumerate(values):
   if value==3: wanted[row][col]=6 if row<3 and col<=4 else 2 if row<5 else 1
 assert program(transfer)==wanted

def test_arc_connects_aligned_color_pairs_with_vertical_precedence() -> None:
 source=[[0]*12 for _ in range(12)]
 for row,col,color in [(1,4,2),(9,4,2),(5,1,3),(5,10,3),(2,8,6),(7,8,6),(8,2,5),(8,9,5)]: source[row][col]=color
 expected=[row[:] for row in source]
 for row,color,left,right in [(5,3,1,10),(8,5,2,9)]:
  for col in range(left,right+1): expected[row][col]=color
 for col,color,top,bottom in [(4,2,1,9),(8,6,2,7)]:
  for row in range(top,bottom+1): expected[row][col]=color
 program=synthesize_arc([(source,expected)])
 transfer=[[0]*20 for _ in range(20)]
 for row,col,color in [(1,3,3),(18,3,3),(2,9,5),(9,9,5),(3,1,2),(3,16,2),(7,7,7),(7,13,7),(14,8,8),(14,14,8)]: transfer[row][col]=color
 wanted=[row[:] for row in transfer]
 for row,color,left,right in [(3,2,1,16),(7,7,7,13),(14,8,8,14)]:
  for col in range(left,right+1): wanted[row][col]=color
 for col,color,top,bottom in [(3,3,1,18),(9,5,2,9)]:
  for row in range(top,bottom+1): wanted[row][col]=color
 assert program(transfer)==wanted

def test_arc_extracts_only_hollow_two_frame_interiors_as_three() -> None:
 source=[[0]*15 for _ in range(12)]
 for top,bottom,left,right in [(1,3,1,5),(5,10,8,13)]:
  for col in range(left,right+1): source[top][col]=source[bottom][col]=2
  for row in range(top,bottom+1): source[row][left]=source[row][right]=2
 for row in range(7,9):
  for col in range(3,5): source[row][col]=2
 expected=[[0]*15 for _ in range(12)]
 for top,bottom,left,right in [(1,3,1,5),(5,10,8,13)]:
  for row in range(top+1,bottom):
   for col in range(left+1,right): expected[row][col]=3
 program=synthesize_arc([(source,expected)])
 transfer=[[0]*25 for _ in range(25)]
 for top,bottom,left,right in [(1,3,1,7),(9,12,15,23),(18,23,1,5)]:
  for col in range(left,right+1): transfer[top][col]=transfer[bottom][col]=2
  for row in range(top,bottom+1): transfer[row][left]=transfer[row][right]=2
 for row in range(7,9):
  for col in range(4,6): transfer[row][col]=2
 wanted=[[0]*25 for _ in range(25)]
 for top,bottom,left,right in [(1,3,1,7),(9,12,15,23),(18,23,1,5)]:
  for row in range(top+1,bottom):
   for col in range(left+1,right): wanted[row][col]=3
 assert program(transfer)==wanted

def test_arc_extends_each_periodic_cross_axis_with_its_own_phase() -> None:
 source=[[0]*14 for _ in range(15)]
 source[6][7:11]=[2,3,8,4]
 for row,value in zip(range(4,8),[4,8,3,2]): source[row][8]=value
 expected=[[0]*14 for _ in range(15)]
 horizontal=[2,3,8,4]
 vertical=[4,8,3,2]
 for col in range(14): expected[6][col]=horizontal[(col-7)%4]
 for row in range(15): expected[row][8]=vertical[(row-4)%4]
 program=synthesize_arc([(source,expected)])
 transfer=[[0]*20 for _ in range(20)]
 transfer[6][5:9]=[4,2,3,1]
 for row,value in zip(range(5,9),[4,2,3,1]): transfer[row][6]=value
 wanted=[[0]*20 for _ in range(20)]
 cycle=[4,2,3,1]
 for col in range(20): wanted[6][col]=cycle[(col-5)%4]
 for row in range(20): wanted[row][6]=cycle[(row-5)%4]
 assert program(transfer)==wanted

def test_arc_connects_all_collinear_one_markers_with_eight() -> None:
 source=[[0]*11 for _ in range(10)]
 for row,col in [(0,4),(2,4),(2,8),(6,1),(6,7),(9,4),(8,9)]: source[row][col]=1
 expected=[row[:] for row in source]
 for row,left,right in [(2,4,8),(6,1,7)]:
  for col in range(left,right+1):
   if expected[row][col]==0: expected[row][col]=8
 for col,top,bottom in [(4,0,9)]:
  for row in range(top,bottom+1):
   if expected[row][col]==0: expected[row][col]=8
 program=synthesize_arc([(source,expected)])
 transfer=[[0]*15 for _ in range(12)]
 for row,col in [(0,2),(0,6),(0,11),(3,4),(5,4),(9,4),(11,4),(8,1),(8,13)]: transfer[row][col]=1
 wanted=[row[:] for row in transfer]
 for row,left,right in [(0,2,11),(8,1,13)]:
  for col in range(left,right+1):
   if wanted[row][col]==0: wanted[row][col]=8
 for row in range(3,12):
  if wanted[row][4]==0: wanted[row][4]=8
 assert program(transfer)==wanted

def test_arc_scales_by_palette_and_adds_block_corner_diagonal_rays() -> None:
 source=[[0,0,0,0,7],[4,4,0,0,7],[4,4,0,0,6],[0,0,0,0,6],[7,7,6,6,6]]
 expected=[[cell for cell in row for _ in range(3)] for row in source for _ in range(3)]
 for row,col,dr,dc in [(2,6,-1,1),(9,6,1,1)]:
  while 0<=row<15 and 0<=col<15 and expected[row][col]==0:
   expected[row][col]=2;row+=dr;col+=dc
 program=synthesize_arc([(source,expected)])
 transfer=[[0,6,6,0,8],[0,6,6,0,8],[0,0,0,0,1],[0,0,0,0,7],[8,8,1,7,9]]
 wanted=[[cell for cell in row for _ in range(5)] for row in transfer for _ in range(5)]
 for row,col,dr,dc in [(10,4,1,-1),(10,15,1,1)]:
  while 0<=row<25 and 0<=col<25 and wanted[row][col]==0:
   wanted[row][col]=2;row+=dr;col+=dc
 assert program(transfer)==wanted

def test_arc_encodes_three_by_three_color_count_as_a_five_line() -> None:
 one=[[4]*3 for _ in range(3)]
 two=[[2,2,2],[3,2,3],[3,3,3]]
 three=[[3,3,3],[4,2,2],[4,4,2]]
 top=[[5,5,5],[0,0,0],[0,0,0]]
 main=[[5,0,0],[0,5,0],[0,0,5]]
 anti=[[0,0,5],[0,5,0],[5,0,0]]
 program=synthesize_arc([(one,top),(two,main),(three,anti)])
 assert program([[4,4,4],[2,3,2],[3,2,3]])==anti

def test_arc_crops_between_eight_capped_five_rails() -> None:
 source=[[0]*11 for _ in range(9)]
 for row,col in [(0,1),(1,9),(7,0),(8,10)]: source[row][col]=8
 top,bottom,left,right=2,7,3,8
 source[top][left]=source[top][right]=source[bottom][left]=source[bottom][right]=8
 for row in range(top+1,bottom): source[row][left]=source[row][right]=5
 source[4][5]=source[6][6]=8
 expected=[row[left:right+1] for row in source[top:bottom+1]]
 program=synthesize_arc([(source,expected)])
 transfer=[[0]*13 for _ in range(14)]
 for row,col in [(0,0),(2,8),(4,12),(13,12)]: transfer[row][col]=8
 top,bottom,left,right=3,12,0,3
 transfer[top][left]=transfer[top][right]=transfer[bottom][left]=transfer[bottom][right]=8
 for row in range(top+1,bottom): transfer[row][left]=transfer[row][right]=5
 transfer[4][1]=transfer[8][2]=transfer[10][1]=8
 assert program(transfer)==[row[left:right+1] for row in transfer[top:bottom+1]]

def test_arc_recovers_a_five_by_five_three_mask_from_axis_symmetry() -> None:
 horizontal=[[4+(row+min(col,15-col))%5 for col in range(16)] for row in range(16)]
 expected_h=[row[3:8][::-1] for row in horizontal[4:9]]
 for row in range(4,9): horizontal[row][8:13]=[3]*5
 vertical=[[4+(col+min(row,15-row))%5 for col in range(16)] for row in range(16)]
 expected_v=[vertical[15-row][7:12] for row in range(5)]
 for row in range(5): vertical[row][7:12]=[3]*5
 program=synthesize_arc([(horizontal,expected_h),(vertical,expected_v)])
 transfer=[[4+(2*row+min(col,15-col))%5 for col in range(16)] for row in range(16)]
 wanted=[row[2:7][::-1] for row in transfer[5:10]]
 for row in range(5,10): transfer[row][9:14]=[3]*5
 assert program(transfer)==wanted

def test_arc_completes_sampled_two_pluses_with_eight() -> None:
 source=[[0]*12 for _ in range(11)]
 for row,col in [(2,8),(3,8),(4,6),(4,8),(4,9),(4,10),(5,8)]: source[row][col]=2
 for row,col in {(r,8) for r in range(2,7)}|{(4,c) for c in range(6,11)}:
  if source[row][col]==0: source[row][col]=5
 expected=[row[:] for row in source]
 for row,col in {(r,8) for r in range(2,7)}|{(4,c) for c in range(6,11)}:
  if expected[row][col]==5: expected[row][col]=8
 program=synthesize_arc([(source,expected)])
 assert program(source)==expected

def test_arc_marks_shared_zero_cells_across_vertical_separator() -> None:
 source=[[0,9,9,1,9,9,9],[0,0,9,1,9,9,0],[9,0,9,1,9,9,0],[0,0,0,1,9,0,0],[0,9,9,1,9,9,9]]
 expected=[[0,0,0],[0,0,0],[0,0,0],[0,8,8],[0,0,0]]
 program=synthesize_arc([(source,expected)])
 transfer=[[9,9,0,1,0,9,0],[0,9,9,1,0,0,0],[9,9,0,1,0,9,0],[9,9,9,1,9,0,9],[0,9,9,1,0,9,9]]
 wanted=[[0,0,8],[8,0,0],[0,0,8],[0,0,0],[8,0,0]]
 assert program(transfer)==wanted

def test_arc_crops_and_repeats_the_object_horizontally_twice() -> None:
 source=[[0]*8 for _ in range(8)]
 motif=[[8,8,0],[0,8,0],[8,8,8]]
 for row,values in enumerate(motif,1): source[row][1:4]=values
 expected=[row+row for row in motif]
 program=synthesize_arc([(source,expected)])
 transfer=[[0]*8 for _ in range(8)]
 motif2=[[0,0,3],[3,3,3],[3,0,0]]
 for row,values in enumerate(motif2,4): transfer[row][1:4]=values
 assert program(transfer)==[row+row for row in motif2]

def test_arc_projects_boundary_eights_with_perpendicular_two_shifts() -> None:
 source=[[0]*10 for _ in range(14)]
 source[0][2]=source[0][6]=8
 for row in (3,7,11): source[row][9]=2
 expected=[row[:] for row in source]
 for row in range(14):
  crossed=sum(step<=row for step in (3,7,11))
  for col in (2-crossed,6-crossed):
   if col>=0 and expected[row][col]!=2: expected[row][col]=8
 program=synthesize_arc([(source,expected)])
 transfer=[[0]*17 for _ in range(12)]
 for row in (2,5,8,10): transfer[row][16]=8
 for col in (2,6,11): transfer[11][col]=2
 wanted=[row[:] for row in transfer]
 for col in range(17):
  crossed=sum(step>=col for step in (2,6,11))
  for row in (2-crossed,5-crossed,8-crossed,10-crossed):
   if row>=0 and wanted[row][col]!=2: wanted[row][col]=8
 assert program(transfer)==wanted

def test_arc_fills_five_square_interiors_by_side_length() -> None:
 source=[[0]*12 for _ in range(12)]
 for top,left,side in [(0,1,4),(5,6,3),(7,0,5)]:
  for row in range(top,top+side):
   for col in range(left,left+side):
    if row in (top,top+side-1) or col in (left,left+side-1): source[row][col]=5
 expected=[row[:] for row in source]
 for top,left,side in [(0,1,4),(5,6,3),(7,0,5)]:
  for row in range(top+1,top+side-1):
   for col in range(left+1,left+side-1): expected[row][col]=side+3
 program=synthesize_arc([(source,expected)])
 assert program(source)==expected

def test_arc_classifies_touching_five_lines_and_squares() -> None:
 source=[[0]*10 for _ in range(8)]
 for cells in [((1,1),(1,2),(2,1),(2,2)),((2,3),(2,4),(2,5)),((3,3),(4,3),(5,3)),((4,4),(4,5),(5,4),(5,5))]:
  for row,col in cells: source[row][col]=5
 expected=[[0]*10 for _ in range(8)]
 for cells,label in [(((1,1),(1,2),(2,1),(2,2)),8),(((2,3),(2,4),(2,5)),2),(((3,3),(4,3),(5,3)),2),(((4,4),(4,5),(5,4),(5,5)),8)]:
  for row,col in cells: expected[row][col]=label
 program=synthesize_arc([(source,expected)])
 assert program(source)==expected

def test_arc_draws_a_three_plus_at_the_midpoint_between_ones() -> None:
 horizontal=[[0]*10 for _ in range(10)];horizontal[4][1]=horizontal[4][7]=1
 expected=[row[:] for row in horizontal]
 for row,col in [(4,4),(3,4),(5,4),(4,3),(4,5)]: expected[row][col]=3
 program=synthesize_arc([(horizontal,expected)])
 vertical=[[0]*12 for _ in range(12)];vertical[1][6]=vertical[9][6]=1
 wanted=[row[:] for row in vertical]
 for row,col in [(5,6),(4,6),(6,6),(5,5),(5,7)]: wanted[row][col]=3
 assert program(vertical)==wanted

def test_arc_fills_eight_l_triomino_missing_corners_with_one() -> None:
 source=[[0]*8 for _ in range(8)]
 for row,col in [(1,1),(1,2),(2,2),(4,5),(5,4),(5,5)]: source[row][col]=8
 expected=[row[:] for row in source];expected[2][1]=expected[4][4]=1
 program=synthesize_arc([(source,expected)])
 transfer=[[0]*7 for _ in range(7)]
 for row,col in [(0,5),(0,6),(1,6),(1,0),(1,1),(2,0),(3,3),(4,3),(4,4),(5,1),(6,0),(6,1)]: transfer[row][col]=8
 wanted=[row[:] for row in transfer]
 for row,col in [(1,5),(2,1),(3,4),(5,0)]: wanted[row][col]=1
 assert program(transfer)==wanted

def test_arc_surrounds_twos_with_one_neighborhoods() -> None:
 source=[[0]*8 for _ in range(8)];source[0][7]=source[6][2]=2;source[2][3]=3;source[4][6]=8
 expected=[row[:] for row in source]
 for center_row,center_col in [(0,7),(6,2)]:
  for row in range(max(0,center_row-1),min(8,center_row+2)):
   for col in range(max(0,center_col-1),min(8,center_col+2)):
    if expected[row][col]==0: expected[row][col]=1
 program=synthesize_arc([(source,expected)])
 transfer=[[0]*10 for _ in range(10)];transfer[1][2]=transfer[3][7]=transfer[7][5]=2;transfer[0][8]=transfer[5][1]=7;transfer[9][9]=5
 wanted=[row[:] for row in transfer]
 for center_row,center_col in [(1,2),(3,7),(7,5)]:
  for row in range(center_row-1,center_row+2):
   for col in range(center_col-1,center_col+2):
    if wanted[row][col]==0: wanted[row][col]=1
 assert program(transfer)==wanted

def test_arc_connects_matching_color_pairs_diagonally() -> None:
 source=[[0]*8 for _ in range(8)]
 for row,col,color in [(0,2,2),(2,0,2),(0,4,6),(3,7,6),(4,1,4),(7,4,4)]: source[row][col]=color
 expected=[row[:] for row in source]
 for color,(row_a,col_a),(row_b,col_b) in [(2,(0,2),(2,0)),(6,(0,4),(3,7)),(4,(4,1),(7,4))]:
  for step in range(abs(row_b-row_a)+1): expected[row_a+step][col_a+(1 if col_b>col_a else -1)*step]=color
 program=synthesize_arc([(source,expected)])
 transfer=[[0]*10 for _ in range(10)]
 for row,col,color in [(0,6,3),(3,3,3),(0,9,9),(3,6,9),(1,0,7),(7,6,7),(4,0,6),(7,3,6),(5,9,4),(9,5,4)]: transfer[row][col]=color
 wanted=[row[:] for row in transfer]
 for color,(row_a,col_a),(row_b,col_b) in [(3,(0,6),(3,3)),(9,(0,9),(3,6)),(7,(1,0),(7,6)),(6,(4,0),(7,3)),(4,(5,9),(9,5))]:
  for step in range(abs(row_b-row_a)+1): wanted[row_a+step][col_a+(1 if col_b>col_a else -1)*step]=color
 assert program(transfer)==wanted

def test_arc_expands_a_three_by_three_motif_as_its_own_block_mask() -> None:
 source=[[0]*9 for _ in range(9)]
 motif=[[8,8,0],[0,0,8],[8,0,0]]
 for row,values in enumerate(motif): source[row][:3]=values
 expected=[[0]*9 for _ in range(9)]
 for tile_row in range(3):
  for tile_col in range(3):
   if motif[tile_row][tile_col]:
    for row,values in enumerate(motif): expected[tile_row*3+row][tile_col*3:tile_col*3+3]=values
 program=synthesize_arc([(source,expected)])
 transfer=[[0]*9 for _ in range(9)]
 motif2=[[2,0,0],[2,2,0],[0,2,2]]
 for row,values in enumerate(motif2,3): transfer[row][:3]=values
 wanted=[[0]*9 for _ in range(9)]
 for tile_row in range(3):
  for tile_col in range(3):
   if motif2[tile_row][tile_col]:
    for row,values in enumerate(motif2): wanted[tile_row*3+row][tile_col*3:tile_col*3+3]=values
 assert program(transfer)==wanted

def test_arc_completes_the_missing_quarter_turn_copy_with_two() -> None:
 def rotated(cell: tuple[int,int],center_twice: tuple[int,int]) -> tuple[int,int]:
  row_twice,col_twice=2*cell[0],2*cell[1];center_row_twice,center_col_twice=center_twice
  return ((center_row_twice+col_twice-center_col_twice)//2,(center_col_twice-row_twice+center_row_twice)//2)
 def case(seed: set[tuple[int,int]],center_twice: tuple[int,int],missing_turn: int) -> tuple[list[list[int]],list[list[int]]]:
  turns=[];current=seed
  for _ in range(4): turns.append(current);current={rotated(cell,center_twice) for cell in current}
  source_cells=set().union(*(turn for index,turn in enumerate(turns) if index!=missing_turn))
  completed=set().union(*turns);source=[[0]*10 for _ in range(10)];expected=[[0]*10 for _ in range(10)]
  for row,col in source_cells: source[row][col]=expected[row][col]=1
  for row,col in completed-source_cells: expected[row][col]=2
  return source,expected
 source,expected=case({(1,3),(1,4),(1,5),(2,4),(2,5),(3,4)},(9,9),3)
 program=synthesize_arc([(source,expected)])
 transfer,wanted=case({(1,3),(1,4),(1,5),(1,6),(2,5),(3,5)},(10,10),2)
 assert program(transfer)==wanted

def test_arc_projects_twos_to_adjacent_eight_rails_with_frames() -> None:
 source=[[0]*11 for _ in range(12)]
 for col in range(11): source[5][col]=8
 source[1][2]=source[9][7]=2
 expected=[row[:] for row in source]
 for marker_row,col in [(1,2),(9,7)]:
  for row in range(min(marker_row,5),max(marker_row,5)+1): expected[row][col]=2
  for row in range(4,7):
   for frame_col in range(col-1,col+2): expected[row][frame_col]=8
  expected[5][col]=2
 program=synthesize_arc([(source,expected)])
 transfer=[[0]*16 for _ in range(13)]
 for row in range(13): transfer[row][3]=transfer[row][12]=8
 for row,col in [(2,0),(6,8),(10,15)]: transfer[row][col]=2
 wanted=[row[:] for row in transfer];impacts=[];paths=set()
 for row,col,targets in [(2,0,(3,)),(6,8,(3,12)),(10,15,(12,))]:
  for target in targets:
   impacts.append((row,target))
   paths.update((row,path_col) for path_col in range(min(col,target),max(col,target)+1))
 for row,col in paths: wanted[row][col]=2
 for row,target in impacts:
   for frame_row in range(row-1,row+2):
    for frame_col in range(target-1,target+2): wanted[frame_row][frame_col]=8
   wanted[row][target]=2
 assert program(transfer)==wanted

def test_arc_packs_column_markers_into_a_three_wide_snake() -> None:
 source=[[0]*10 for _ in range(10)]
 for row,col,value in [(4,0,3),(2,1,1),(8,2,8),(2,4,6),(5,6,7),(7,9,9)]: source[row][col]=value
 expected=[[3,1,8],[9,7,6],[0,0,0]]
 program=synthesize_arc([(source,expected)])
 transfer=[[0]*10 for _ in range(10)]
 for row,col,value in [(7,0,5),(3,1,2),(9,2,9),(5,3,3),(1,4,5),(8,5,4),(2,6,9),(4,7,6),(0,9,1)]: transfer[row][col]=value
 assert program(transfer)==[[5,2,9],[4,5,3],[9,6,1]]

def test_arc_slides_a_three_object_to_a_two_rail_and_caps_it_with_eight() -> None:
 source=[[0]*6 for _ in range(15)]
 for col in range(6): source[12][col]=2
 shape=[[3,3,0,0,0,0],[3,0,0,0,0,0],[3,3,0,3,3,0],[0,3,3,3,0,0]]
 for row,values in enumerate(shape,1): source[row]=values
 expected=[[0]*6 for _ in range(15)];expected[7]=[8]*6
 for row,values in enumerate(shape,8): expected[row]=values
 expected[12]=[2]*6
 program=synthesize_arc([(source,expected)])
 transfer=[[0]*18 for _ in range(4)]
 for row in range(4): transfer[row][4]=2
 shape2=[[0,3,3],[3,0,3],[3,3,3],[3,0,0]]
 for row,values in enumerate(shape2): transfer[row][11:14]=values
 wanted=[[0]*18 for _ in range(4)]
 for row,values in enumerate(shape2): wanted[row][5:8]=values
 for row in range(4): wanted[row][4]=2;wanted[row][8]=8
 assert program(transfer)==wanted

def test_arc_selects_the_unique_hollow_rectangle_color() -> None:
 source=[[0]*13 for _ in range(12)]
 for top,left,height,width,color in [(0,0,3,4,2),(1,6,4,3,5),(7,0,3,3,7),(7,4,4,5,8)]:
  for row in range(top,top+height):
   for col in range(left,left+width): source[row][col]=color
 for row in range(4,9):
  for col in range(10,13):
   if row in (4,8) or col in (10,12): source[row][col]=6
 source2=[[0]*13 for _ in range(12)]
 for top,left,height,width,color in [(0,0,4,3,1),(0,5,3,5,3),(7,0,4,4,6),(7,5,3,5,9)]:
  for row in range(top,top+height):
   for col in range(left,left+width): source2[row][col]=color
 for row in range(3,9):
  for col in range(10,13):
   if row in (3,8) or col in (10,12): source2[row][col]=4
 program=synthesize_arc([(source,[[6]]),(source2,[[4]])])
 transfer=[[0]*15 for _ in range(14)]
 for top,left,height,width,color in [(0,0,6,8,2),(0,10,5,4,3),(6,9,4,4,4),(8,1,3,3,5),(9,4,3,4,8)]:
  for row in range(top,top+height):
   for col in range(left,left+width): transfer[row][col]=color
 for row in range(11,14):
  for col in range(10,14):
   if row in (11,13) or col in (10,13): transfer[row][col]=7
 assert program(transfer)==[[7]]

def test_arc_expands_a_vertical_seven_line_as_an_alternating_triangle() -> None:
 source=[[0]*7 for _ in range(5)]
 for row in range(4): source[row][3]=7
 expected=[row[:] for row in source]
 for row in range(4):
  for col in range(3-(3-row),3+(3-row)+1): expected[row][col]=7 if abs(col-3)%2==0 else 8
 program=synthesize_arc([(source,expected)])
 transfer=[[0]*9 for _ in range(9)]
 for row in range(7): transfer[row][5]=7
 wanted=[row[:] for row in transfer]
 for row in range(7):
  radius=6-row
  for col in range(max(0,5-radius),min(9,5+radius+1)): wanted[row][col]=7 if abs(col-5)%2==0 else 8
 assert program(transfer)==wanted

def test_arc_propagates_glyph_annotations_from_a_unique_exemplar() -> None:
 structure={(1,0):4,(1,1):4,(2,0):4,(2,2):4,(3,1):4,(3,2):4,(1,2):2}
 annotations={(0,0):1,(0,1):3,(2,3):3,(3,3):1}
 transforms=[lambda r,c:(r,c),lambda r,c:(r,-c),lambda r,c:(-r,-c),lambda r,c:(c,r),lambda r,c:(-c,r)]
 def place(canvas: list[list[int]],offset: tuple[int,int],kind: int,annotate: bool) -> None:
  transformed={transforms[kind](row,col):value for (row,col),value in structure.items()};top=min(row for row,_ in transformed);left=min(col for _,col in transformed)
  for (row,col),value in transformed.items(): canvas[offset[0]+row-top][offset[1]+col-left]=value
  if annotate:
   for (row,col),value in annotations.items():
    mapped=transforms[kind](row,col);canvas[offset[0]+mapped[0]-top][offset[1]+mapped[1]-left]=value
 source=[[0]*18 for _ in range(14)];expected=[[0]*18 for _ in range(14)]
 for canvas in (source,expected): place(canvas,(1,1),0,True);place(canvas,(1,10),1,canvas is expected);place(canvas,(8,3),2,canvas is expected)
 program=synthesize_arc([(source,expected)])
 transfer=[[0]*18 for _ in range(15)];wanted=[[0]*18 for _ in range(15)]
 for canvas in (transfer,wanted): place(canvas,(1,2),3,True);place(canvas,(2,11),0,canvas is wanted);place(canvas,(9,7),4,canvas is wanted)
 assert program(transfer)==wanted

def test_arc_recolors_threes_by_the_nearest_opposite_edge_rail() -> None:
 source=[[0]*10 for _ in range(10)];source[0]=[4]*10;source[-1]=[7]*10
 for row,col in [(2,1),(2,7),(3,3),(6,4),(7,8)]: source[row][col]=3
 expected=[row[:] for row in source]
 for row,col in [(2,1),(2,7),(3,3)]: expected[row][col]=4
 for row,col in [(6,4),(7,8)]: expected[row][col]=7
 program=synthesize_arc([(source,expected)])
 transfer=[[0]*10 for _ in range(10)]
 for row in range(10): transfer[row][0]=5;transfer[row][9]=4
 for row,col in [(0,1),(1,5),(1,8),(3,3),(4,6),(5,3),(7,4),(8,2),(8,6)]: transfer[row][col]=3
 wanted=[row[:] for row in transfer]
 for row,col in [(0,1),(3,3),(5,3),(7,4),(8,2)]: wanted[row][col]=5
 for row,col in [(1,5),(1,8),(4,6),(8,6)]: wanted[row][col]=4
 assert program(transfer)==wanted

def test_arc_compacts_each_column_downward_preserving_color_order() -> None:
 source=[[0,4,0,9],[0,0,0,0],[0,4,6,0],[1,0,0,0]]
 expected=[[0,0,0,0],[0,0,0,0],[0,4,0,0],[1,4,6,9]]
 program=synthesize_arc([(source,expected)])
 transfer=[[0,2,0,4,3],[5,0,0,0,0],[0,0,6,0,0],[5,2,0,4,0],[5,0,0,0,0]]
 wanted=[[0,0,0,0,0],[0,0,0,0,0],[5,0,0,0,0],[5,2,0,4,0],[5,2,6,4,3]]
 assert program(transfer)==wanted

def test_arc_removes_eight_neighbor_isolated_foreground_cells() -> None:
 source=[[0]*11 for _ in range(12)]
 for row,col in [(0,1),(1,0),(2,4),(3,4),(4,2),(4,3),(5,3),(6,2),(8,5),(9,5),(9,6),(10,4),(2,7),(5,8),(11,1)]: source[row][col]=8
 expected=[row[:] for row in source]
 for row,col in [(2,7),(5,8),(11,1)]: expected[row][col]=0
 program=synthesize_arc([(source,expected)])
 transfer=[[0]*14 for _ in range(13)]
 signal={(0,1),(1,0),(1,7),(1,8),(2,8),(3,3),(4,4),(5,5),(7,10),(8,10),(8,11),(11,1),(11,2)}
 noise={(0,4),(3,12),(6,1),(10,8),(12,13)}
 for row,col in signal|noise: transfer[row][col]=3
 wanted=[row[:] for row in transfer]
 for row,col in noise: wanted[row][col]=0
 assert program(transfer)==wanted

def test_arc_draws_full_seven_eight_crosses_with_two_intersections() -> None:
 source=[[0]*9 for _ in range(9)];source[2][2]=8;source[6][6]=7
 expected=[[0]*9 for _ in range(9)]
 for col in range(9): expected[2][col]=8;expected[6][col]=7
 for row in range(9): expected[row][2]=8;expected[row][6]=7
 expected[2][6]=expected[6][2]=2
 program=synthesize_arc([(source,expected)])
 transfer=[[0]*11 for _ in range(10)];transfer[1][7]=8;transfer[8][3]=7
 wanted=[[0]*11 for _ in range(10)]
 for col in range(11): wanted[1][col]=8;wanted[8][col]=7
 for row in range(10): wanted[row][7]=8;wanted[row][3]=7
 wanted[1][3]=wanted[8][7]=2
 assert program(transfer)==wanted

def test_arc_draws_two_step_zigzag_rays_from_an_eight() -> None:
 def expected(anchor: tuple[int,int]) -> list[list[int]]:
  result=[[0]*13 for _ in range(13)];result[anchor[0]][anchor[1]]=8
  for directions in [((-1,0),(0,1)),((1,0),(0,-1))]:
   row,col=anchor;segment=0;stopped=False
   while not stopped:
    dr,dc=directions[segment%2]
    for _ in range(2):
     row,col=row+dr,col+dc
     if not (0<=row<13 and 0<=col<13): stopped=True;break
     result[row][col]=5
    segment+=1
  return result
 source=[[0]*13 for _ in range(13)];source[3][4]=8
 program=synthesize_arc([(source,expected((3,4)))])
 transfer=[[0]*13 for _ in range(13)];transfer[5][5]=8
 assert program(transfer)==expected((5,5))

def test_arc_decodes_a_monochrome_color_as_a_five_glyph() -> None:
 one=[[1,1,1,0,0],[0,1,0,1,0],[1,0,0,0,1],[0,0,1,0,0],[1,0,0,1,0]]
 two=[[2,0,2,0,2],[2,0,0,0,2],[2,2,0,0,0],[2,0,0,2,2],[2,2,2,0,2]]
 three=[[0,3,0,3,0],[3,3,0,0,0],[0,3,0,0,0],[0,0,3,0,0],[3,3,3,0,0]]
 plus=[[0,5,0],[5,5,5],[0,5,0]];top_t=[[5,5,5],[0,5,0],[0,5,0]];bottom_t=[[0,0,5],[0,0,5],[5,5,5]]
 program=synthesize_arc([(one,plus),(two,top_t),(three,bottom_t)])
 transfer=[[1,1,1,1,0],[0,0,1,0,1],[0,1,0,0,0],[0,1,0,0,1],[0,0,1,0,0]]
 assert program(transfer)==plus

def test_arc_marks_a_full_line_crossing_neighborhood_with_four() -> None:
 source=[[0]*8 for _ in range(8)]
 for row in range(8): source[row][4]=6
 for col in range(8): source[4][col]=8
 source[4][4]=6
 expected=[row[:] for row in source]
 for row in range(3,6):
  for col in range(3,6): expected[row][col]=4
 expected[4][4]=6
 program=synthesize_arc([(source,expected)])
 transfer=[[0]*12 for _ in range(12)]
 for row in range(12): transfer[row][8]=5
 for col in range(12): transfer[6][col]=3
 transfer[6][8]=5
 wanted=[row[:] for row in transfer]
 for row in range(5,8):
  for col in range(7,10): wanted[row][col]=4
 wanted[6][8]=5
 assert program(transfer)==wanted

def test_arc_interleaves_two_uniform_rows_as_a_checkerboard() -> None:
 source=[[3]*6,[9]*6]
 expected=[[3,9,3,9,3,9],[9,3,9,3,9,3]]
 program=synthesize_arc([(source,expected)])
 transfer=[[6]*8,[2]*8]
 assert program(transfer)==[[6,2,6,2,6,2,6,2],[2,6,2,6,2,6,2,6]]

def test_arc_recolors_five_rectangles_by_the_nearest_top_legend() -> None:
 source=[[0,1,0,0,0,4,0,0,7,0],[0]*10]+[[0]*10 for _ in range(8)]
 for top,left,height,width in [(2,0,4,4),(2,7,4,3),(7,3,2,4)]:
  for row in range(top,top+height):
   for col in range(left,left+width): source[row][col]=5
 expected=[row[:] for row in source]
 for top,left,height,width,color in [(2,0,4,4,1),(2,7,4,3,7),(7,3,2,4,4)]:
  for row in range(top,top+height):
   for col in range(left,left+width): expected[row][col]=color
 program=synthesize_arc([(source,expected)])
 transfer=[[3,0,0,0,6,0,0,0,9,0],[0]*10]+[[0]*10 for _ in range(8)]
 for top,left,height,width in [(2,2,4,5),(2,8,7,2),(7,0,2,4)]:
  for row in range(top,top+height):
   for col in range(left,left+width): transfer[row][col]=5
 wanted=[row[:] for row in transfer]
 for top,left,height,width,color in [(2,2,4,5,6),(2,8,7,2,9),(7,0,2,4,3)]:
  for row in range(top,top+height):
   for col in range(left,left+width): wanted[row][col]=color
 assert program(transfer)==wanted

def test_arc_fills_five_frame_holes_from_matching_colored_shapes() -> None:
 source=[[0]*14 for _ in range(12)]
 for top,left,height,width,hole in [(0,0,5,6,{(1,1),(1,2),(1,3),(2,3)}),(6,7,5,7,{(1,1),(1,2),(1,3),(1,4),(2,1),(2,2),(2,3),(2,4)})]:
  for row in range(height):
   for col in range(width):
    if row in (0,height-1) or col in (0,width-1) or (row,col) not in hole: source[top+row][left+col]=5
 for row,col in [(5,0),(5,1),(5,2),(6,2)]: source[row][col]=3
 for row in range(2):
  for col in range(4): source[3+row][9+col]=9
 for row,col in [(0,8),(0,9),(0,10),(1,10)]: source[row][col]=6
 source[10][1]=6
 expected=[row[:] for row in source]
 for row,col in [(5,0),(5,1),(5,2),(6,2)]: expected[row][col]=0
 for row in range(2):
  for col in range(4): expected[3+row][9+col]=0
 for row,col in [(1,1),(1,2),(1,3),(2,3)]: expected[row][col]=3
 for row in range(7,9):
  for col in range(8,12): expected[row][col]=9
 program=synthesize_arc([(source,expected)])
 transfer=[[0]*10 for _ in range(10)]
 for top,left,height,width,hole in [(0,2,5,5,{(1,1),(1,2),(1,3),(2,2)}),(7,3,3,7,{(1,1),(1,2),(1,3)})]:
  for row in range(height):
   for col in range(width):
    if row in (0,height-1) or col in (0,width-1) or (row,col) not in hole: transfer[top+row][left+col]=5
 for row,col in [(5,0),(5,1),(5,2),(6,1)]: transfer[row][col]=7
 for col in range(3): transfer[2][7+col]=4
 transfer[0][9]=transfer[4][9]=2
 wanted=[row[:] for row in transfer]
 for row,col in [(5,0),(5,1),(5,2),(6,1),(2,7),(2,8),(2,9)]: wanted[row][col]=0
 for row,col in [(1,3),(1,4),(1,5),(2,4)]: wanted[row][col]=7
 for col in range(4,7): wanted[8][col]=4
 assert program(transfer)==wanted

def test_arc_broadcasts_one_populated_panel_across_a_divider_lattice() -> None:
 panel=[[0,7,0,0],[2,0,0,3],[0,0,8,8],[5,0,0,0]]
 source=[[0]*9 for _ in range(9)]
 source[4]=[4]*9
 for row in range(9): source[row][4]=4
 for row in range(4): source[5+row][:4]=panel[row]
 expected=[row[:] for row in source]
 for top in (0,5):
  for left in (0,5):
   for row in range(4): expected[top+row][left:left+4]=panel[row]
 program=synthesize_arc([(source,expected)])
 transfer=[[0]*14 for _ in range(9)]
 transfer[4]=[4]*14
 for row in range(9):
  transfer[row][4]=transfer[row][9]=4
 for row in range(4): transfer[row][5:9]=panel[row]
 wanted=[row[:] for row in transfer]
 for top in (0,5):
  for left in (0,5,10):
   for row in range(4): wanted[top+row][left:left+4]=panel[row]
 assert program(transfer)==wanted

def test_arc_expands_rectangle_markers_using_an_external_glyph() -> None:
 source=[[8]*18 for _ in range(16)]
 for top,bottom,left,right,markers in [(1,7,1,8,[(3,3)]),(9,14,7,16,[(10,13),(13,9)])]:
  for row in range(top,bottom+1):
   for col in range(left,right+1): source[row][col]=1
  for row,col in markers: source[row][col]=3
 for row,col,color in [(3,12,2),(3,13,2),(3,14,3),(3,15,2),(3,16,2),(1,14,4),(2,14,4),(4,14,4),(5,14,4),(2,13,3),(2,15,3),(4,13,3),(4,15,3)]: source[row][col]=color
 expected=[row[:] for row in source]
 for row,col,color in [(3,12,8),(3,13,8),(3,14,8),(3,15,8),(3,16,8),(1,14,8),(2,14,8),(4,14,8),(5,14,8),(2,13,8),(2,15,8),(4,13,8),(4,15,8)]: expected[row][col]=color
 for top,bottom,left,right,markers in [(1,7,1,8,[(3,3)]),(9,14,7,16,[(10,13),(13,9)])]:
  for row,col in markers:
   for target_col in range(left,right+1): expected[row][target_col]=2
  for row,col in markers:
   for target_row in range(top,bottom+1): expected[target_row][col]=4
  for row,col in markers:
   for dr in (-1,1):
    for dc in (-1,1): expected[row+dr][col+dc]=3
  for row,col in markers: expected[row][col]=3
 program=synthesize_arc([(source,expected)])
 assert program(source)==expected

def test_arc_projects_markers_below_an_arch_to_the_bottom() -> None:
 source=[[0]*16 for _ in range(17)]
 for row,col in [(2,7),(3,6),(3,7),(3,8),(4,5),(4,6),(4,8),(4,9),(5,4),(5,10)]: source[row][col]=9
 for row,col in [(1,7),(8,6),(10,7),(13,9),(12,2),(16,14)]: source[row][col]=3
 expected=[row[:] for row in source]
 for col,start in [(6,5),(7,4),(9,5)]:
  for row in range(start,17): expected[row][col]=3
 program=synthesize_arc([(source,expected)])
 transfer=[[0]*18 for _ in range(15)]
 for row,col in [(1,9),(2,8),(2,9),(2,10),(3,7),(3,8),(3,10),(3,11),(4,6),(4,12)]: transfer[row][col]=1
 for row,col in [(7,8),(9,10),(12,4),(14,16)]: transfer[row][col]=6
 wanted=[row[:] for row in transfer]
 for col,start in [(8,4),(10,4)]:
  for row in range(start,15): wanted[row][col]=6
 assert program(transfer)==wanted

def test_arc_assembles_four_rotations_as_a_pinwheel() -> None:
 source=[[8,5,0],[8,5,3],[0,3,2]]
 clockwise=[[0,8,8],[3,5,5],[2,3,0]]
 half_turn=[[2,3,0],[3,5,8],[0,5,8]]
 counterclockwise=[[0,3,2],[5,5,3],[8,8,0]]
 expected=[source[row]+clockwise[row] for row in range(3)]+[counterclockwise[row]+half_turn[row] for row in range(3)]
 program=synthesize_arc([(source,expected)])
 transfer=[[1,2,3,4],[5,6,7,8],[9,0,1,2],[3,4,5,6]]
 cw=[list(row) for row in zip(*transfer[::-1])]
 half=[list(row) for row in zip(*cw[::-1])]
 ccw=[list(row) for row in zip(*half[::-1])]
 wanted=[transfer[row]+cw[row] for row in range(4)]+[ccw[row]+half[row] for row in range(4)]
 assert program(transfer)==wanted

def test_arc_marks_uniform_rows_with_five() -> None:
 source=[[4,4,4],[2,3,2],[2,3,3]]
 expected=[[5,5,5],[0,0,0],[0,0,0]]
 program=synthesize_arc([(source,expected)])
 transfer=[[7,7,7,7,7],[1,2,1,2,1],[8,8,8,8,8],[3,3,4,3,3]]
 assert program(transfer)==[[5]*5,[0]*5,[5]*5,[0]*5]

def test_arc_extends_sparse_seeds_downward() -> None:
 source=[[0,0,6],[0,4,0],[3,0,0]]
 expected=[[0,0,6],[0,4,6],[3,4,6]]
 program=synthesize_arc([(source,expected)])
 transfer=[[5,0,0,0,8],[0,0,3,0,0],[0,7,0,0,0],[0,0,0,0,0]]
 assert program(transfer)==[[5,0,0,0,8],[5,0,3,0,8],[5,7,3,0,8],[5,7,3,0,8]]

def test_arc_completes_panel_lattice_from_densest_motif() -> None:
 source=[[0]*11 for _ in range(11)]
 source[5]=[8]*11
 for row in range(11): source[row][5]=8
 ring={(1,1),(1,2),(1,3),(2,1),(2,3),(3,1),(3,2),(3,3)}
 for row,col in ring: source[row][col]=2
 for row,col in {(1,1),(2,1),(3,1)}: source[row][6+col]=2
 expected=[row[:] for row in source]
 for top in (0,6):
  for left in (0,6):
   for row,col in ring:
    if expected[top+row][left+col]==0: expected[top+row][left+col]=8
 program=synthesize_arc([(source,expected)])
 transfer=[[0]*17 for _ in range(11)]
 transfer[5]=[9]*17
 for row in range(11): transfer[row][5]=transfer[row][11]=9
 cross={(1,2),(2,1),(2,2),(2,3),(3,2)}
 for row,col in cross: transfer[6+row][6+col]=4
 for row,col in {(1,2),(2,2)}: transfer[row][12+col]=4
 wanted=[row[:] for row in transfer]
 for top in (0,6):
  for left in (0,6,12):
   for row,col in cross:
    if wanted[top+row][left+col]==0: wanted[top+row][left+col]=9
 assert program(transfer)==wanted
