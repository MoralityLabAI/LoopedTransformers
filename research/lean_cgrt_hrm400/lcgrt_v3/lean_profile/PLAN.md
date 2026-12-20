# Local routing test for a general topology theorem

The theorem and the decision procedure have been proved in Lean before the planner test. Test how the existing 27B planner translates notation and operator order into one of two typed MCP requests. Use the eight fixed examples in tasks.py, one answer per example at temperature zero with seed 17. The planner sees a translation protocol and the question. The expected requests stay with the evaluator.

Require exact agreement in tool, positive chain length, composition order, signs, and complement positions. Score each first reply before any correction. Retain invalid replies. For a syntactically valid request, independently recompute the worker answer and check the resulting Lean theorem. Keep translation accuracy separate from correctness of the submitted formal statement. Use a direct typed invocation of the expected request as a control. The controller gains no credit for that control.

This is development work on one family. The eight prompts are correlated examples. No held-out transfer or mechanism claim. No speed claim from differences in model startup, operating system cache state, parallel load, or repeated queries. Keep the exact general mathematics distinct from these engineering checks.
