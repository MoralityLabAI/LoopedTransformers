# BC01 supervised digit readout diagnostic

Four fixed folds group all exact shared prompts and keep each counterfactual pair together. Ridge strength is 1. Feature scaling and the intercept use the training fold. The learned readout chooses among ten digits, so the restricted fixed-head column supplies the matched answer-alphabet comparison.

Every row below scores the same 64 prompt cases. All outcomes remain exposed development data.

## pilot32

32 pair IDs contain 50 unique prompts and 19 connected components. Exact prompt, pair and component overlap across every train/test boundary is zero.

| Coda blocks | Fixed head, full vocabulary | Fixed head, ten digits | Cross-fitted ridge | Shuffled training labels | Training-majority baseline |
|---:|---:|---:|---:|---:|---:|
| 0 | 0/64 | 11/64 | 16/64 | 7/64 | 6/64 |
| 1 | 0/64 | 13/64 | 14/64 | 7/64 | 6/64 |
| 2 | 4/64 | 13/64 | 15/64 | 5/64 | 6/64 |
| 3 | 10/64 | 14/64 | 22/64 | 4/64 | 6/64 |
| 4 | 20/64 | 29/64 | 33/64 | 6/64 | 6/64 |
| 5 | 46/64 | 52/64 | 40/64 | 7/64 | 6/64 |
| 6 | 64/64 | 64/64 | 56/64 | 8/64 | 6/64 |
| 7 | 64/64 | 64/64 | 57/64 | 6/64 | 6/64 |

Ridge accuracy across the four held-out folds:

- Coda 0: 12.5%, 43.8%, 18.8%, 25.0%.
- Coda 3: 37.5%, 56.2%, 18.8%, 25.0%.
- Coda 7: 75.0%, 93.8%, 93.8%, 93.8%.

## stress32

32 pair IDs contain 64 unique prompts and 32 connected components. Exact prompt, pair and component overlap across every train/test boundary is zero.

| Coda blocks | Fixed head, full vocabulary | Fixed head, ten digits | Cross-fitted ridge | Shuffled training labels | Training-majority baseline |
|---:|---:|---:|---:|---:|---:|
| 0 | 0/64 | 6/64 | 12/64 | 4/64 | 4/64 |
| 1 | 0/64 | 7/64 | 7/64 | 6/64 | 4/64 |
| 2 | 0/64 | 6/64 | 13/64 | 10/64 | 4/64 |
| 3 | 0/64 | 8/64 | 13/64 | 9/64 | 4/64 |
| 4 | 1/64 | 3/64 | 16/64 | 10/64 | 4/64 |
| 5 | 4/64 | 10/64 | 19/64 | 5/64 | 4/64 |
| 6 | 21/64 | 21/64 | 20/64 | 6/64 | 4/64 |
| 7 | 28/64 | 28/64 | 19/64 | 8/64 | 4/64 |

Ridge accuracy across the four held-out folds:

- Coda 0: 18.8%, 18.8%, 12.5%, 25.0%.
- Coda 3: 31.2%, 31.2%, 6.2%, 12.5%.
- Coda 7: 31.2%, 50.0%, 12.5%, 25.0%.

## Scope and uncertainty

The folds describe variation within these finite suites. Their training sets overlap, and the prompt-sharing components do not certify independent draws from a task population. No confidence interval or confirmation claim is attached to these counts. A single fixed shuffle supplies a diagnostic control; it does not estimate a null tail.

In the elementary suite, all copy pairs belong to one prompt-sharing component. That component must be held out together, leaving its training fold without copy examples. Per-operation counts and complete fold membership remain in the receipts.

Supervised accuracy shows that the frozen states support this fitted ten-class mapping. The readout can learn associations between operand features and the target digit, so these results do not identify a completed reasoning step. Poor probe accuracy also depends on the fixed regularization, training size and feature scaling. Those settings were left unchanged after the results were observed.

The probe leaves Basil's weights unchanged. Replacing its general vocabulary decoder, preserving free generation, and teaching the core to work with a smaller coda remain separate experiments.
