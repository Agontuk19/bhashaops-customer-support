# Interruption and resumption (extractor_lora_v1_epoch1_test)
- First run (same command, adapter extractor_lora_v1/adapter_epoch1, extraction only) stalled at 144/168 records
  after ~1h06m: memory thrashing on the 8 GB Mac (swap ~6.2 GB used, process in uninterruptible state, no write for 37 min). No error.
- Stopped the process (kill -9 after plain kill was pending). The 144 saved predictions were verified before resuming:
  144 unique ids, 0 malformed lines, SHA-256 saved; test checksums OK.
- Resumed with the identical command; run_eval.py skips ids already in predictions_extraction.jsonl (resumable by design),
  so no completed prediction is regenerated. Test files, adapter and settings unchanged. This is still ONE evaluation run.
- Resume completed the final 24 records in 39 s (swap peaked ~2.2 GB); 168/168, first 144 byte-identical to the backup.
