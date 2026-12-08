# v6 live tests, ranking with lap times (checkpoints s1, 16 validation roads, 3 laps asked)

- **clean laps** = completed laps never 3+ wheels over the line (out of 48 = 16 x 3 per setting)
- **laps with an exit** = completed, but the car went out and came back: counted for the timing only
- **pace** = lap time / the fastest of the 4 models on the same road, mode and lap number, averaged over all the model's laps (1.00 = always the fastest; 1.05 = 5 % slower)
- **rank** = clean laps, then pace

## 3 %

| rank | model | clean laps (of 48) | laps with an exit | all laps | pace | seconds over the line |
|---|---|---|---|---|---|---|
| 1 | v6.0 wide | **18** | 7 | 25 | 1.007 | 29.4 |
| 2 | v6.1 v5.1-net | **18** | 9 | 27 | 1.012 | 32.8 |
| 3 | v6.3 control | **14** | 17 | 31 | 1.018 | 41.5 |
| 4 | v6.2 wide+side+anti-place | **13** | 8 | 21 | 1.009 | 23.1 |

## safe

| rank | model | clean laps (of 48) | laps with an exit | all laps | pace | seconds over the line |
|---|---|---|---|---|---|---|
| 1 | v6.3 control | **21** | 13 | 34 | 1.033 | 32.2 |
| 2 | v6.1 v5.1-net | **19** | 10 | 29 | 1.045 | 19.8 |
| 3 | v6.0 wide | **17** | 14 | 31 | 1.051 | 28.4 |
| 4 | v6.2 wide+side+anti-place | **15** | 10 | 25 | 1.077 | 34.6 |

## Both modes together

| rank | model | clean laps (of 96) | laps with an exit | pace |
|---|---|---|---|---|
| 1 | v6.1 v5.1-net | **37** | 19 | 1.029 |
| 2 | v6.3 control | **35** | 30 | 1.026 |
| 3 | v6.0 wide | **35** | 21 | 1.031 |
| 4 | v6.2 wide+side+anti-place | **28** | 18 | 1.046 |
