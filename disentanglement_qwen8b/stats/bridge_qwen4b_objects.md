# Bridge run: this implementation's stage 2 on Qwen3-VL-4B against the team's

300 cluttered and 75 clean validation pictures, layer 16. Criteria fixed in README note 5 before the run.

- clean: 74/75 right against the team's 74/75
- nothing: 145/300 right against the team's 145/300
- oracle: 295/300 right against the team's 295/300
- lin_a: chosen setting 'k=1' (team 'k=1')
- lin_b: chosen setting 'rank=16 strength=0.1' (team 'rank=16 strength=0.1')
- lin_a: gain over A -7.3 points (team's 95% range [-10.3, -4.3])
- lin_b: gain over A +4.3 points (team's 95% range [1.3, 7.3])
- mlp: gain over A +35.7 points (team's 95% range [29.7, 41.7])
- mlp_random: gain over A -2.0 points (reported, not judged)

## Verdict

- PASS: clean within 3 pictures of the team
- PASS: nothing within 3 pictures of the team
- PASS: oracle within 3 pictures of the team
- PASS: lin_a chose the team's setting
- PASS: lin_b chose the team's setting
- PASS: lin_a gain inside the team's range
- PASS: lin_b gain inside the team's range
- PASS: mlp gain inside the team's range

**The bridge holds.**
