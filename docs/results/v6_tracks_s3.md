# v6 live tests on the 16 validation roads (never trained on), checkpoints s3

Each run: 3 laps asked. **laps** = laps done out of 3; **over** = seconds with 3+ wheels over the line; **lap** = mean lap time of the completed laps.

## Overall

| model | mode | roads finished (3/3) | laps done (of 3 per road) | seconds over the line | off the road | mean delay ms | runs |
|---|---|---|---|---|---|---|---|
| v6.0 wide | 0 % | **0/5** | 2/15 | 12.6 | 3 | 8 | 5 |
| v6.1 v5.1-net | 0 % | **0/5** | 1/15 | 12.2 | 2 | 12 | 5 |
| v6.2 wide+side+anti-place | 0 % | **0/5** | 1/15 | 16.2 | 3 | 8 | 5 |
| v6.3 control | 0 % | **0/5** | 1/15 | 12.8 | 2 | 9 | 5 |
| v6.0 wide | 1 % | **1/5** | 4/15 | 8.1 | 2 | 8 | 5 |
| v6.1 v5.1-net | 1 % | **0/5** | 1/15 | 17.0 | 2 | 10 | 5 |
| v6.2 wide+side+anti-place | 1 % | **0/5** | 1/15 | 11.7 | 2 | 8 | 5 |
| v6.3 control | 1 % | **1/5** | 3/15 | 10.6 | 3 | 8 | 5 |
| v6.0 wide | 2 % | **2/5** | 6/15 | 7.4 | 1 | 9 | 5 |
| v6.1 v5.1-net | 2 % | **0/5** | 4/15 | 16.3 | 2 | 10 | 5 |
| v6.2 wide+side+anti-place | 2 % | **0/5** | 1/15 | 12.2 | 2 | 8 | 5 |
| v6.3 control | 2 % | **1/5** | 3/15 | 9.8 | 2 | 9 | 5 |
| v6.0 wide | 3 % | **1/5** | 5/15 | 12.8 | 1 | 8 | 5 |
| v6.1 v5.1-net | 3 % | **0/5** | 2/15 | 14.1 | 1 | 11 | 5 |
| v6.2 wide+side+anti-place | 3 % | **0/5** | 1/15 | 15.8 | 1 | 7 | 5 |
| v6.3 control | 3 % | **0/5** | 1/15 | 15.8 | 4 | 10 | 5 |
| v6.0 wide | 4 % | **1/5** | 4/15 | 15.5 | 2 | 8 | 5 |
| v6.1 v5.1-net | 4 % | **0/5** | 2/15 | 19.6 | 1 | 11 | 5 |
| v6.2 wide+side+anti-place | 4 % | **0/5** | 2/15 | 15.5 | 1 | 7 | 5 |
| v6.3 control | 4 % | **0/5** | 3/15 | 12.3 | 1 | 8 | 5 |
| v6.0 wide | 5 % | **1/5** | 5/15 | 10.5 | 1 | 8 | 5 |
| v6.1 v5.1-net | 5 % | **1/5** | 4/15 | 9.3 | 0 | 10 | 5 |
| v6.2 wide+side+anti-place | 5 % | **1/5** | 4/15 | 24.6 | 0 | 7 | 5 |
| v6.3 control | 5 % | **1/5** | 3/15 | 14.2 | 3 | 9 | 5 |
| v6.0 wide | 6 % | **2/5** | 8/15 | 8.3 | 1 | 9 | 5 |
| v6.1 v5.1-net | 6 % | **1/5** | 4/15 | 8.7 | 1 | 11 | 5 |
| v6.2 wide+side+anti-place | 6 % | **1/5** | 3/15 | 10.1 | 1 | 7 | 5 |
| v6.3 control | 6 % | **1/5** | 6/15 | 12.2 | 1 | 10 | 5 |
| v6.0 wide | 7 % | **3/5** | 9/15 | 5.0 | 0 | 8 | 5 |
| v6.1 v5.1-net | 7 % | **1/5** | 3/15 | 8.6 | 1 | 11 | 5 |
| v6.2 wide+side+anti-place | 7 % | **1/5** | 4/15 | 17.8 | 1 | 7 | 5 |
| v6.3 control | 7 % | **1/5** | 5/15 | 10.3 | 2 | 10 | 5 |
| v6.0 wide | 8 % | **3/5** | 10/15 | 3.8 | 0 | 9 | 5 |
| v6.1 v5.1-net | 8 % | **1/5** | 3/15 | 6.2 | 1 | 10 | 5 |
| v6.2 wide+side+anti-place | 8 % | **2/5** | 6/15 | 6.4 | 0 | 7 | 5 |
| v6.3 control | 8 % | **1/5** | 5/15 | 19.1 | 1 | 11 | 5 |
| v6.0 wide | safe | **3/5** | 10/15 | 15.2 | 0 | 9 | 5 |
| v6.1 v5.1-net | safe | **1/5** | 4/15 | 13.3 | 0 | 11 | 5 |
| v6.2 wide+side+anti-place | safe | **1/5** | 4/15 | 22.6 | 1 | 9 | 5 |
| v6.3 control | safe | **1/5** | 4/15 | 11.1 | 2 | 11 | 5 |

## Per road, 0 %  (laps done of 3 / seconds over / mean lap s)

| road | v6.0 wide | v6.1 v5.1-net | v6.2 wide+side+anti-place | v6.3 control |
|---|---|---|---|---|
| generated_track | 1/3 · 2.2 s · 8.2 (off the road, 36.2 m) | 1/3 · 3.1 s · 8.2 (off the road, 29.8 m) | 1/3 · 2.1 s · 8.1 (off the road, 34.1 m) | 1/3 · 2.4 s · 8.1 (off the road, 36.9 m) |
| mini_monaco | 0/3 · 0.8 s (stuck, 10.3 m) | 0/3 · 0.0 s (stuck, 19.3 m) | 0/3 · 0.2 s (stuck, 10.9 m) | 0/3 · 0.1 s (stuck, 11.2 m) |
| roboracingleague_1 | 1/3 · 5.2 s · 31.1 (off the road, 68.1 m) | 0/3 · 4.3 s (stuck, 22.1 m) | 0/3 · 10.4 s (stuck, 11.5 m) | 0/3 · 6.1 s (stuck, 41.4 m) |
| warehouse | 0/3 · 2.8 s (stuck, 14.9 m) | 0/3 · 3.4 s (stuck, 14.9 m) | 0/3 · 1.9 s (off the road, 15.1 m) | 0/3 · 2.9 s (stuck, 14.8 m) |
| warren | 0/3 · 1.4 s (off the road, 45.6 m) | 0/3 · 1.4 s (off the road, 43.6 m) | 0/3 · 1.6 s (off the road, 43.3 m) | 0/3 · 1.4 s (off the road, 43.8 m) |

## Per road, 1 %  (laps done of 3 / seconds over / mean lap s)

| road | v6.0 wide | v6.1 v5.1-net | v6.2 wide+side+anti-place | v6.3 control |
|---|---|---|---|---|
| generated_track | 3/3 · 1.6 s · 7.4 | 1/3 · 4.7 s · 8.2 (off the road, 34.3 m) | 1/3 · 2.2 s · 8.1 (off the road, 34.0 m) | 3/3 · 4.0 s · 7.6 |
| mini_monaco | 0/3 · 0.1 s (stuck, 19.6 m) | 0/3 · 0.1 s (stuck, 50.1 m) | 0/3 · 0.3 s (stuck, 49.9 m) | 0/3 · 0.2 s (stuck, 19.5 m) |
| roboracingleague_1 | 1/3 · 1.6 s · 15.7 (off the road, 68.3 m) | 0/3 · 6.0 s (stuck, 35.3 m) | 0/3 · 3.3 s (stuck, 11.5 m) | 0/3 · 2.3 s (off the road, 35.1 m) |
| warehouse | 0/3 · 3.2 s (stuck, 33.5 m) | 0/3 · 2.6 s (off the road, 15.0 m) | 0/3 · 1.9 s (off the road, 14.9 m) | 0/3 · 2.6 s (off the road, 15.2 m) |
| warren | 0/3 · 1.5 s (off the road, 44.4 m) | 0/3 · 3.6 s (stuck, 43.1 m) | 0/3 · 3.9 s (stuck, 43.0 m) | 0/3 · 1.4 s (off the road, 44.9 m) |

## Per road, 2 %  (laps done of 3 / seconds over / mean lap s)

| road | v6.0 wide | v6.1 v5.1-net | v6.2 wide+side+anti-place | v6.3 control |
|---|---|---|---|---|
| generated_track | 3/3 · 1.6 s · 7.5 | 1/3 · 4.0 s · 8.2 (stuck, 36.2 m) | 1/3 · 3.2 s · 8.1 (stuck, 34.1 m) | 3/3 · 3.0 s · 7.6 |
| mini_monaco | 0/3 · 0.0 s (stuck, 10.5 m) | 2/3 · 0.1 s · 17.5 (stuck, 156.7 m) | 0/3 · 0.1 s (stuck, 11.1 m) | 0/3 · 0.1 s (stuck, 10.6 m) |
| roboracingleague_1 | 3/3 · 2.0 s · 13.0 | 1/3 · 7.8 s · 38.5 (stuck, 81.9 m) | 0/3 · 5.5 s (stuck, 16.4 m) | 0/3 · 2.1 s (off the road, 35.4 m) |
| warehouse | 0/3 · 2.3 s (stuck, 33.4 m) | 0/3 · 2.9 s (off the road, 15.0 m) | 0/3 · 1.9 s (off the road, 15.1 m) | 0/3 · 3.2 s (stuck, 14.9 m) |
| warren | 0/3 · 1.5 s (off the road, 44.1 m) | 0/3 · 1.6 s (off the road, 43.0 m) | 0/3 · 1.6 s (off the road, 43.0 m) | 0/3 · 1.4 s (off the road, 43.8 m) |

## Per road, 3 %  (laps done of 3 / seconds over / mean lap s)

| road | v6.0 wide | v6.1 v5.1-net | v6.2 wide+side+anti-place | v6.3 control |
|---|---|---|---|---|
| generated_track | 3/3 · 1.2 s · 7.5 | 1/3 · 4.0 s · 8.2 (off the road, 54.0 m) | 1/3 · 1.9 s · 8.1 (off the road, 35.1 m) | 1/3 · 4.8 s · 8.2 (off the road, 43.7 m) |
| mini_monaco | 1/3 · 0.1 s · 18.2 (stuck, 79.3 m) | 0/3 · 0.1 s (stuck, 19.4 m) | 0/3 · 2.2 s (stuck, 20.6 m) | 0/3 · 0.8 s (stuck, 11.1 m) |
| roboracingleague_1 | 1/3 · 5.5 s · 15.8 (off the road, 83.4 m) | 1/3 · 3.9 s · 12.9 (time out, 65.8 m) | 0/3 · 2.4 s (stuck, 8.9 m) | 0/3 · 6.1 s (off the road, 35.3 m) |
| warehouse | 0/3 · 3.0 s (stuck, 35.9 m) | 0/3 · 3.5 s (stuck, 14.8 m) | 0/3 · 5.3 s (stuck, 14.9 m) | 0/3 · 2.6 s (off the road, 15.0 m) |
| warren | 0/3 · 3.0 s (stuck, 43.0 m) | 0/3 · 2.8 s (stuck, 43.0 m) | 0/3 · 4.0 s (stuck, 43.1 m) | 0/3 · 1.4 s (off the road, 43.8 m) |

## Per road, 4 %  (laps done of 3 / seconds over / mean lap s)

| road | v6.0 wide | v6.1 v5.1-net | v6.2 wide+side+anti-place | v6.3 control |
|---|---|---|---|---|
| generated_track | 3/3 · 1.4 s · 7.5 | 1/3 · 4.0 s · 8.3 (off the road, 54.5 m) | 2/3 · 5.2 s · 7.9 (stuck, 64.5 m) | 2/3 · 4.8 s · 7.9 (time out, 62.3 m) |
| mini_monaco | 0/3 · 0.1 s (stuck, 49.1 m) | 0/3 · 0.1 s (stuck, 19.4 m) | 0/3 · 0.1 s (stuck, 49.5 m) | 1/3 · 0.0 s · 18.4 (stuck, 79.0 m) |
| roboracingleague_1 | 1/3 · 10.6 s · 15.8 (stuck, 65.6 m) | 1/3 · 8.6 s · 16.1 (stuck, 65.6 m) | 0/3 · 2.6 s (stuck, 8.9 m) | 0/3 · 2.6 s (stuck, 10.7 m) |
| warehouse | 0/3 · 1.8 s (off the road, 35.9 m) | 0/3 · 3.4 s (stuck, 14.8 m) | 0/3 · 5.2 s (stuck, 14.9 m) | 0/3 · 3.4 s (stuck, 14.9 m) |
| warren | 0/3 · 1.6 s (off the road, 45.3 m) | 0/3 · 3.6 s (stuck, 43.4 m) | 0/3 · 2.5 s (off the road, 43.8 m) | 0/3 · 1.4 s (off the road, 43.7 m) |

## Per road, 5 %  (laps done of 3 / seconds over / mean lap s)

| road | v6.0 wide | v6.1 v5.1-net | v6.2 wide+side+anti-place | v6.3 control |
|---|---|---|---|---|
| generated_track | 3/3 · 0.7 s · 7.5 | 3/3 · 1.4 s · 7.6 | 3/3 · 4.5 s · 7.9 | 3/3 · 2.2 s · 7.7 |
| mini_monaco | 0/3 · 0.1 s (stuck, 49.0 m) | 1/3 · 0.2 s · 18.4 (stuck, 88.1 m) | 0/3 · 0.1 s (stuck, 19.5 m) | 0/3 · 0.1 s (stuck, 19.6 m) |
| roboracingleague_1 | 1/3 · 3.5 s · 15.9 (off the road, 65.3 m) | 0/3 · 0.7 s (time out, 35.3 m) | 0/3 · 2.6 s (stuck, 8.9 m) | 0/3 · 7.6 s (off the road, 35.2 m) |
| warehouse | 1/3 · 3.5 s · 12.3 (stuck, 61.3 m) | 0/3 · 3.4 s (stuck, 14.8 m) | 0/3 · 5.5 s (stuck, 14.9 m) | 0/3 · 2.8 s (off the road, 14.9 m) |
| warren | 0/3 · 2.7 s (stuck, 43.0 m) | 0/3 · 3.8 s (stuck, 43.1 m) | 1/3 · 12.0 s · 13.2 (time out, 94.6 m) | 0/3 · 1.5 s (off the road, 43.2 m) |

## Per road, 6 %  (laps done of 3 / seconds over / mean lap s)

| road | v6.0 wide | v6.1 v5.1-net | v6.2 wide+side+anti-place | v6.3 control |
|---|---|---|---|---|
| generated_track | 3/3 · 0.7 s · 7.6 | 3/3 · 1.1 s · 7.7 | 3/3 · 0.0 s · 7.6 | 3/3 · 0.3 s · 7.6 |
| mini_monaco | 0/3 · 0.1 s (stuck, 10.8 m) | 0/3 · 0.1 s (stuck, 20.2 m) | 0/3 · 2.3 s (stuck, 20.6 m) | 2/3 · 0.1 s · 18.0 (stuck, 187.1 m) |
| roboracingleague_1 | 3/3 · 2.3 s · 15.4 | 1/3 · 1.4 s · 16.4 (time out, 59.7 m) | 0/3 · 2.5 s (stuck, 11.3 m) | 0/3 · 4.5 s (stuck, 35.2 m) |
| warehouse | 2/3 · 3.7 s · 11.8 (stuck, 107.9 m) | 0/3 · 3.0 s (stuck, 14.8 m) | 0/3 · 1.8 s (off the road, 14.8 m) | 1/3 · 5.8 s · 13.1 (stuck, 61.4 m) |
| warren | 0/3 · 1.6 s (off the road, 43.0 m) | 0/3 · 3.1 s (off the road, 43.5 m) | 0/3 · 3.5 s (stuck, 44.0 m) | 0/3 · 1.5 s (off the road, 43.1 m) |

## Per road, 7 %  (laps done of 3 / seconds over / mean lap s)

| road | v6.0 wide | v6.1 v5.1-net | v6.2 wide+side+anti-place | v6.3 control |
|---|---|---|---|---|
| generated_track | 3/3 · 0.0 s · 7.6 | 3/3 · 1.5 s · 7.7 | 3/3 · 0.0 s · 7.7 | 3/3 · 0.1 s · 7.6 |
| mini_monaco | 0/3 · 1.6 s (stuck, 19.6 m) | 0/3 · 0.0 s (stuck, 19.6 m) | 0/3 · 0.1 s (stuck, 19.5 m) | 0/3 · 0.1 s (stuck, 20.1 m) |
| roboracingleague_1 | 3/3 · 0.0 s · 15.7 | 0/3 · 0.7 s (time out, 35.4 m) | 0/3 · 2.6 s (stuck, 9.0 m) | 0/3 · 4.7 s (stuck, 35.0 m) |
| warehouse | 3/3 · 0.0 s · 11.6 | 0/3 · 2.9 s (stuck, 14.8 m) | 0/3 · 2.6 s (stuck, 14.8 m) | 2/3 · 3.8 s · 12.5 (off the road, 107.9 m) |
| warren | 0/3 · 3.4 s (stuck, 43.1 m) | 0/3 · 3.5 s (off the road, 43.5 m) | 1/3 · 12.4 s · 13.6 (off the road, 95.2 m) | 0/3 · 1.6 s (off the road, 43.3 m) |

## Per road, 8 %  (laps done of 3 / seconds over / mean lap s)

| road | v6.0 wide | v6.1 v5.1-net | v6.2 wide+side+anti-place | v6.3 control |
|---|---|---|---|---|
| generated_track | 3/3 · 0.0 s · 7.7 | 3/3 · 0.0 s · 7.8 | 3/3 · 0.0 s · 7.7 | 3/3 · 2.0 s · 7.8 |
| mini_monaco | 0/3 · 0.1 s (stuck, 19.6 m) | 0/3 · 0.1 s (stuck, 11.2 m) | 0/3 · 0.1 s (stuck, 19.5 m) | 0/3 · 0.1 s (stuck, 49.3 m) |
| roboracingleague_1 | 3/3 · 0.0 s · 15.7 | 0/3 · 0.7 s (time out, 35.4 m) | 0/3 · 3.4 s (stuck, 11.6 m) | 0/3 · 10.4 s (stuck, 35.2 m) |
| warehouse | 3/3 · 0.0 s · 11.7 | 0/3 · 2.9 s (stuck, 14.8 m) | 0/3 · 3.0 s (stuck, 14.9 m) | 2/3 · 5.0 s · 12.7 (stuck, 107.8 m) |
| warren | 1/3 · 3.6 s · 13.6 (stuck, 94.0 m) | 0/3 · 2.6 s (off the road, 43.7 m) | 3/3 · 0.0 s · 12.5 | 0/3 · 1.6 s (off the road, 43.4 m) |

## Per road, safe  (laps done of 3 / seconds over / mean lap s)

| road | v6.0 wide | v6.1 v5.1-net | v6.2 wide+side+anti-place | v6.3 control |
|---|---|---|---|---|
| generated_track | 3/3 · 0.8 s · 7.7 | 3/3 · 3.3 s · 7.9 | 3/3 · 4.4 s · 8.0 | 3/3 · 1.9 s · 7.9 |
| mini_monaco | 0/3 · 0.1 s (stuck, 19.8 m) | 0/3 · 0.1 s (stuck, 19.5 m) | 0/3 · 0.1 s (stuck, 19.4 m) | 1/3 · 0.0 s · 18.9 (stuck, 79.1 m) |
| roboracingleague_1 | 3/3 · 0.0 s · 15.7 | 1/3 · 4.0 s · 16.6 (stuck, 60.2 m) | 0/3 · 2.7 s (stuck, 11.3 m) | 0/3 · 4.5 s (stuck, 35.3 m) |
| warehouse | 3/3 · 0.5 s · 11.8 | 0/3 · 2.9 s (stuck, 14.8 m) | 0/3 · 3.1 s (stuck, 14.8 m) | 0/3 · 3.1 s (off the road, 15.4 m) |
| warren | 1/3 · 13.9 s · 13.6 (stuck, 94.9 m) | 0/3 · 3.1 s (stuck, 43.0 m) | 1/3 · 12.3 s · 13.6 (off the road, 95.2 m) | 0/3 · 1.6 s (off the road, 43.2 m) |
