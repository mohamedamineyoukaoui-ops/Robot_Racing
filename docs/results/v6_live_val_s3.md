# v6 live tests on the 16 validation roads (never trained on), checkpoints s3

Each run: 3 laps asked. **laps** = laps done out of 3; **over** = seconds with 3+ wheels over the line; **lap** = mean lap time of the completed laps.

## Overall

| model | mode | roads finished (3/3) | laps done (of 3 per road) | seconds over the line | off the road | mean delay ms | runs |
|---|---|---|---|---|---|---|---|
| v6.0 wide | 3 % | **13/16** | 40/48 | 22.1 | 3 | 9 | 16 |
| v6.1 v5.1-net | 3 % | **12/16** | 39/48 | 26.4 | 4 | 11 | 16 |
| v6.2 wide+side+anti-place | 3 % | **9/16** | 30/48 | 49.1 | 7 | 8 | 16 |
| v6.3 control | 3 % | **14/16** | 42/48 | 13.0 | 2 | 8 | 16 |
| v6.0 wide | safe | **14/16** | 42/48 | 15.0 | 2 | 9 | 16 |
| v6.1 v5.1-net | safe | **11/16** | 37/48 | 23.4 | 5 | 12 | 16 |
| v6.2 wide+side+anti-place | safe | **7/16** | 27/48 | 60.9 | 9 | 8 | 16 |
| v6.3 control | safe | **13/16** | 40/48 | 31.8 | 3 | 9 | 16 |

## Per road, 3 %  (laps done of 3 / seconds over / mean lap s)

| road | v6.0 wide | v6.1 v5.1-net | v6.2 wide+side+anti-place | v6.3 control |
|---|---|---|---|---|
| gtrack2 | 3/3 · 0.0 s · 6.9 | 3/3 · 0.0 s · 7.0 | 3/3 · 0.0 s · 7.0 | 3/3 · 0.0 s · 6.9 |
| mix12 | 3/3 · 0.8 s · 14.4 | 3/3 · 2.6 s · 14.6 | 1/3 · 6.5 s · 15.3 (off the road, 126.3 m) | 3/3 · 1.4 s · 14.5 |
| mix18 | 0/3 · 1.7 s (off the road, 43.7 m) | 0/3 · 1.4 s (off the road, 45.3 m) | 0/3 · 2.0 s (off the road, 43.7 m) | 0/3 · 1.4 s (off the road, 44.1 m) |
| mix26 | 3/3 · 0.0 s · 10.7 | 3/3 · 0.0 s · 10.5 | 3/3 · 0.0 s · 10.6 | 3/3 · 0.0 s · 10.8 |
| mix38 | 3/3 · 2.4 s · 10.5 | 3/3 · 0.2 s · 10.6 | 3/3 · 6.2 s · 11.1 | 3/3 · 0.8 s · 10.5 |
| mix46 | 3/3 · 0.0 s · 16.1 | 3/3 · 2.8 s · 16.1 | 3/3 · 5.8 s · 15.9 | 3/3 · 0.0 s · 16.4 |
| mix60 | 0/3 · 1.8 s (off the road, 45.0 m) | 3/3 · 2.0 s · 18.9 | 3/3 · 9.3 s · 19.1 | 3/3 · 0.7 s · 18.7 |
| mix62 | 1/3 · 2.5 s · 16.4 (off the road, 71.6 m) | 1/3 · 1.6 s · 16.1 (off the road, 67.2 m) | 0/3 · 1.4 s (off the road, 35.9 m) | 0/3 · 2.0 s (off the road, 61.6 m) |
| mix63 | 3/3 · 0.0 s · 18.7 | 3/3 · 0.0 s · 19.0 | 3/3 · 0.0 s · 18.6 | 3/3 · 0.0 s · 18.8 |
| mix71 | 3/3 · 7.5 s · 11.0 | 1/3 · 3.0 s · 11.6 (off the road, 62.8 m) | 1/3 · 5.2 s · 11.6 (off the road, 68.8 m) | 3/3 · 3.2 s · 10.9 |
| mix8 | 3/3 · 4.3 s · 13.0 | 1/3 · 2.2 s · 13.7 (off the road, 60.8 m) | 1/3 · 2.0 s · 13.2 (off the road, 60.3 m) | 3/3 · 3.2 s · 13.1 |
| mix9 | 3/3 · 0.0 s · 8.5 | 3/3 · 0.1 s · 8.5 | 0/3 · 1.3 s (off the road, 29.0 m) | 3/3 · 0.1 s · 8.6 |
| rrl3 | 3/3 · 1.1 s · 14.6 | 3/3 · 0.9 s · 14.6 | 3/3 · 6.6 s · 13.9 | 3/3 · 0.0 s · 14.5 |
| tight1 | 3/3 · 0.0 s · 12.2 | 3/3 · 9.7 s · 12.5 | 0/3 · 2.9 s (off the road, 31.7 m) | 3/3 · 0.0 s · 12.2 |
| warehouse3 | 3/3 · 0.0 s · 9.9 | 3/3 · 0.0 s · 9.9 | 3/3 · 0.0 s · 9.9 | 3/3 · 0.1 s · 9.8 |
| warren3 | 3/3 · 0.0 s · 10.7 | 3/3 · 0.0 s · 10.7 | 3/3 · 0.0 s · 10.5 | 3/3 · 0.0 s · 10.5 |

## Per road, safe  (laps done of 3 / seconds over / mean lap s)

| road | v6.0 wide | v6.1 v5.1-net | v6.2 wide+side+anti-place | v6.3 control |
|---|---|---|---|---|
| gtrack2 | 3/3 · 0.0 s · 7.1 | 3/3 · 0.0 s · 7.3 | 3/3 · 0.0 s · 7.1 | 3/3 · 0.0 s · 7.1 |
| mix12 | 3/3 · 0.7 s · 15.0 | 0/3 · 2.8 s (off the road, 63.5 m) | 0/3 · 1.7 s (off the road, 59.5 m) | 3/3 · 11.7 s · 15.3 |
| mix18 | 0/3 · 1.4 s (off the road, 45.0 m) | 0/3 · 1.4 s (off the road, 45.1 m) | 0/3 · 1.3 s (off the road, 43.6 m) | 0/3 · 1.5 s (off the road, 45.5 m) |
| mix26 | 3/3 · 0.0 s · 11.2 | 3/3 · 0.0 s · 10.9 | 3/3 · 0.0 s · 11.0 | 3/3 · 0.0 s · 11.3 |
| mix38 | 3/3 · 0.9 s · 10.6 | 3/3 · 3.8 s · 11.1 | 3/3 · 5.8 s · 11.3 | 3/3 · 4.1 s · 11.1 |
| mix46 | 3/3 · 0.0 s · 16.7 | 3/3 · 0.5 s · 17.0 | 3/3 · 0.0 s · 16.6 | 3/3 · 0.0 s · 17.0 |
| mix60 | 0/3 · 2.9 s (off the road, 44.8 m) | 3/3 · 2.1 s · 20.1 | 2/3 · 9.2 s · 20.3 (off the road, 194.9 m) | 3/3 · 4.8 s · 17.3 |
| mix62 | 3/3 · 1.6 s · 16.2 | 1/3 · 2.6 s · 16.8 (off the road, 67.1 m) | 0/3 · 1.5 s (off the road, 36.6 m) | 0/3 · 2.0 s (off the road, 61.5 m) |
| mix63 | 3/3 · 0.0 s · 19.5 | 3/3 · 0.0 s · 19.7 | 3/3 · 24.6 s · 18.4 | 3/3 · 0.0 s · 19.4 |
| mix71 | 3/3 · 4.0 s · 11.5 | 2/3 · 6.2 s · 11.4 (off the road, 107.7 m) | 2/3 · 7.5 s · 11.2 (off the road, 113.8 m) | 3/3 · 4.7 s · 11.1 |
| mix8 | 3/3 · 3.5 s · 13.5 | 1/3 · 2.1 s · 14.2 (off the road, 61.6 m) | 1/3 · 2.0 s · 13.7 (off the road, 59.8 m) | 1/3 · 1.8 s · 14.1 (off the road, 62.5 m) |
| mix9 | 3/3 · 0.0 s · 9.0 | 3/3 · 1.8 s · 8.9 | 0/3 · 1.4 s (off the road, 29.4 m) | 3/3 · 0.5 s · 9.0 |
| rrl3 | 3/3 · 0.0 s · 15.1 | 3/3 · 0.0 s · 15.1 | 1/3 · 4.2 s · 15.5 (off the road, 69.4 m) | 3/3 · 0.0 s · 14.8 |
| tight1 | 3/3 · 0.0 s · 12.7 | 3/3 · 0.0 s · 12.8 | 0/3 · 1.8 s (off the road, 32.5 m) | 3/3 · 0.8 s · 12.5 |
| warehouse3 | 3/3 · 0.0 s · 10.2 | 3/3 · 0.0 s · 10.3 | 3/3 · 0.0 s · 10.3 | 3/3 · 0.0 s · 10.2 |
| warren3 | 3/3 · 0.0 s · 11.1 | 3/3 · 0.0 s · 11.1 | 3/3 · 0.0 s · 11.0 | 3/3 · 0.0 s · 10.9 |
