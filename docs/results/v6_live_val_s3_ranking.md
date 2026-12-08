# v6 live tests, ranking with lap times (checkpoints s3, 16 validation roads (never trained on), 3 laps asked)

- **clean laps** = completed laps never 3+ wheels over the line (out of 48 = 16 x 3 per setting)
- **laps with an exit** = completed, but the car went out and came back: counted for the timing only
- **pace** = lap time / the fastest of the 4 models on the same road, mode and lap number, averaged over all the model's laps (1.00 = always the fastest; 1.05 = 5 % slower)
- **rank** = clean laps, then pace

## 3 %

| rank | model | clean laps (of 48) | laps with an exit | all laps | pace | seconds over the line |
|---|---|---|---|---|---|---|
| 1 | v6.3 control | **25** | 17 | 42 | 1.010 | 12.9 |
| 2 | v6.0 wide | **24** | 16 | 40 | 1.011 | 22.1 |
| 3 | v6.1 v5.1-net | **20** | 19 | 39 | 1.015 | 26.4 |
| 4 | v6.2 wide+side+anti-place | **15** | 15 | 30 | 1.011 | 49.1 |

## safe

| rank | model | clean laps (of 48) | laps with an exit | all laps | pace | seconds over the line |
|---|---|---|---|---|---|---|
| 1 | v6.0 wide | **27** | 15 | 42 | 1.014 | 15.0 |
| 2 | v6.3 control | **23** | 17 | 40 | 1.016 | 31.9 |
| 3 | v6.1 v5.1-net | **21** | 16 | 37 | 1.038 | 23.3 |
| 4 | v6.2 wide+side+anti-place | **15** | 12 | 27 | 1.035 | 60.9 |

## Both modes together

| rank | model | clean laps (of 96) | laps with an exit | pace |
|---|---|---|---|---|
| 1 | v6.0 wide | **51** | 31 | 1.012 |
| 2 | v6.3 control | **48** | 34 | 1.013 |
| 3 | v6.1 v5.1-net | **41** | 35 | 1.026 |
| 4 | v6.2 wide+side+anti-place | **30** | 27 | 1.022 |
