# Keep dictation literal after spelling choices

The local Apple model removed “Actually, wait” from “Cancel the OpenWhisper release. Actually, wait. This is for Friday, October 2.” It shortened “Uh, I need Speakerdesk by 2:15. Ask Bea first.” to “Ask Bea first.” Either omission rules out applying its edits automatically.

The English trial used 25 synthetic messages with four endings each. Both paths started with the intended vocabulary choices, including leaving a physical speaker desk alone. Half the inputs had a leading “Um, ” or “Uh, ” to remove. The exact target preserved every other word and punctuation mark.

| Synthetic messages | Exact with literal text | Exact after cleanup |
| --- | ---: | ---: |
| Already correct | 50/50 | 38/50 |
| Leading filler | 0/50 | 41/50 |

No calls failed in this set. Median generation time including session creation was 1,110 ms and the 95th percentile was 1,488 ms. The 21 mismatches include stylistic edits. This was a scripted comparison with deliberately frequent fillers. It did not measure blind human corrections or time to a usable message.

In a separate 24-message stress check, cleanup kept 5 of 12 controls intact and removed the intended hesitation without other edits in 5 of 12 cases. It deleted “not $50.15,” “not May 18” and “not Joe” from three different corrections. It also invented “the meeting was rescheduled” when asked to preserve quoted words.

The same model drafted notes for two synthetic meetings. It repeated a rejected Friday shipping proposal despite instructions to omit it. For a meeting with no decisions, tasks or open questions, it returned “Jordan liked the coffee.” Keep suggestions tied to source passages and require explicit acceptance.

Run `xcrun swift experiments/dictation-cleanup/compare.swift` on a Mac with the English system model available. Each session receives only synthetic text. The script prints each input, target and output. The 12 December 2026 run used macOS 27.2.1 and Swift 6.4.2. Results can change with system models.
