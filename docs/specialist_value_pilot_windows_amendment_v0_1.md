# Pilot execution amendment: Windows memory monitor

Date: 2026-09-09. Operational repair before any optimizer step or evaluation result.

The frozen pilot corpus was committed as 5908410. The first boolean/401 training attempt raised OSError('Cannot enforce RAM cap') at the initial RAM measurement. No loss, optimizer update, checkpoint or training receipt was produced. This failed launch is preserved here; it is not a failed trained model being retrained.

The original ctypes calls omitted HANDLE argument/return widths. The wrapper research_gym/scripts/specialist_value_pilot_windows_v0_1.py explicitly declares the Windows API types and changes only the resident-memory callback. It preserves the 4 GiB RAM threshold, CPU ceiling, fixed corpus, seeds, model, optimizer and step count. The frozen original source and manifest are not edited.

Register the wrapper hash in a separate operational receipt before relaunch. Confirm a positive resident-memory measurement before running the fixed six jobs. The repaired launch replaces the failed pre-optimizer launch; it adds no model/seed search. Other failures still stop the queue.
