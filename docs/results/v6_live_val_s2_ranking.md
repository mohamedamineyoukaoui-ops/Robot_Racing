# v6 live tests, ranking with lap times (checkpoints s2, 16 validation roads (never trained on), 3 laps asked)

- **clean laps** = completed laps never 3+ wheels over the line (out of 48 = 16 x 3 per setting)
- **laps with an exit** = completed, but the car went out and came back: counted for the timing only
- **pace** = lap time / the fastest of the 4 models on the same road, mode and lap number, averaged over all the model's laps (1.00 = always the fastest; 1.05 = 5 % slower)
- **rank** = clean laps, then pace

## 3 %

| rank | model | clean laps (of 48) | laps with an exit | all laps | pace | seconds over the line |
|---|---|---|---|---|---|---|
| 1 | v6.0 wide | **27** | 14 | 41 | 1.019 | 13.8 |
| 2 | v6.1 v5.1-net | **23** | 11 | 34 | 1.019 | 25.9 |
| 3 | v6.3 control | **22** | 13 | 35 | 1.016 | 36.4 |
| 4 | v6.2 wide+side+anti-place | **13** | 18 | 31 | 1.014 | 43.5 |

## safe

| rank | model | clean laps (of 48) | laps with an exit | all laps | pace | seconds over the line |
|---|---|---|---|---|---|---|
| 1 | v6.1 v5.1-net | **25** | 12 | 37 | 1.017 | 35.6 |
| 2 | v6.0 wide | **25** | 9 | 34 | 1.019 | 20.8 |
| 3 | v6.3 control | **24** | 14 | 38 | 1.023 | 41.5 |
| 4 | v6.2 wide+side+anti-place | **17** | 12 | 29 | 1.014 | 43.4 |

## Both modes together

| rank | model | clean laps (of 96) | laps with an exit | pace |
|---|---|---|---|---|
| 1 | v6.0 wide | **52** | 23 | 1.019 |
| 2 | v6.1 v5.1-net | **48** | 23 | 1.018 |
| 3 | v6.3 control | **46** | 27 | 1.020 |
| 4 | v6.2 wide+side+anti-place | **30** | 30 | 1.014 |
