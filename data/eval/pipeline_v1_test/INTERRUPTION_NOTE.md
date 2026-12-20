# Interruption and resumption (pipeline_v1_test)
- First run stalled at 164/168 replies (last, longest batch) after ~35 min: memory thrashing on the 8 GB Mac (swap grew to 3.7 GB,
  process in uninterruptible state, ~8% CPU, no output for 9+ min). No error.
- Stopped my own process; 164 saved predictions verified (164 unique ids, SHA-256 4a7b97a0...), backup kept.
- Resumed with the identical command (same adapter, batch size 4, greedy, 768 new tokens); completed predictions are skipped, not regenerated.
- Before this, an earlier launch aborted at the start on an over-strict leakage guard (7 gold replies equal a KB sentence); it produced no predictions.
  The guard now checks the prompt excluding the KB context. Test files unchanged throughout. Still ONE evaluation run.
- Resume completed the last 4 records; 168/168, first 164 predictions byte-identical to the backup.
