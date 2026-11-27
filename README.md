# QLoraDerailmentProject
 A 4-bit QLoRA adapter for `Qwen/Qwen2.5-1.5B-Instruct` that forecasts whether a Reddit ChangeMyView (CMV) conversation will *derail*; whether moderators for a personal attack. Given the conversation so far, the model answers `yes` or `no`; the reported score is the relative probability of the `yes` token versus the `no` token.
