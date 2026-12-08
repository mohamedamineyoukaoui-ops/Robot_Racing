# v6 live tests on the 16 validation roads (never trained on), checkpoints s2

Each run: 3 laps asked. **laps** = laps done out of 3; **over** = seconds with 3+ wheels over the line; **lap** = mean lap time of the completed laps.

## Overall

| model | mode | roads finished (3/3) | laps done (of 3 per road) | seconds over the line | off the road | mean delay ms | runs |
|---|---|---|---|---|---|---|---|
| v6.0 wide | 0 % | **0/5** | 1/15 | 14.2 | 2 | 10 | 5 |
| v6.1 v5.1-net | 0 % | **0/5** | 0/15 | 11.2 | 2 | 8 | 5 |
| v6.2 wide+side+anti-place | 0 % | **0/5** | 1/15 | 12.8 | 3 | 9 | 5 |
| v6.3 control | 0 % | **0/5** | 1/15 | 12.0 | 3 | 8 | 5 |
| v6.0 wide | 1 % | **0/5** | 2/15 | 16.4 | 2 | 9 | 5 |
| v6.1 v5.1-net | 1 % | **0/5** | 2/15 | 25.6 | 3 | 8 | 5 |
| v6.2 wide+side+anti-place | 1 % | **0/5** | 1/15 | 17.7 | 3 | 8 | 5 |
| v6.3 control | 1 % | **0/5** | 1/15 | 10.8 | 3 | 8 | 5 |
| v6.0 wide | 2 % | **1/5** | 4/15 | 8.7 | 1 | 8 | 5 |
| v6.1 v5.1-net | 2 % | **0/5** | 2/15 | 12.0 | 3 | 8 | 5 |
| v6.2 wide+side+anti-place | 2 % | **0/5** | 2/15 | 19.4 | 3 | 9 | 5 |
| v6.3 control | 2 % | **0/5** | 1/15 | 9.6 | 3 | 8 | 5 |
| v6.0 wide | 3 % | **2/5** | 8/15 | 10.9 | 1 | 8 | 5 |
| v6.1 v5.1-net | 3 % | **0/5** | 1/15 | 20.2 | 3 | 8 | 5 |
| v6.2 wide+side+anti-place | 3 % | **0/5** | 1/15 | 16.9 | 3 | 9 | 5 |
| v6.3 control | 3 % | **0/5** | 1/15 | 23.5 | 3 | 7 | 5 |
| v6.0 wide | 4 % | **3/5** | 9/15 | 9.7 | 0 | 8 | 5 |
| v6.1 v5.1-net | 4 % | **1/5** | 3/15 | 13.3 | 3 | 8 | 5 |
| v6.2 wide+side+anti-place | 4 % | **0/5** | 1/15 | 15.1 | 3 | 8 | 5 |
| v6.3 control | 4 % | **0/5** | 1/15 | 10.2 | 3 | 7 | 5 |
| v6.0 wide | 5 % | **2/5** | 8/15 | 11.0 | 2 | 8 | 5 |
| v6.1 v5.1-net | 5 % | **1/5** | 4/15 | 6.3 | 3 | 9 | 5 |
| v6.2 wide+side+anti-place | 5 % | **0/5** | 2/15 | 11.5 | 3 | 9 | 5 |
| v6.3 control | 5 % | **0/5** | 1/15 | 10.2 | 3 | 8 | 5 |
| v6.0 wide | 6 % | **2/5** | 8/15 | 9.6 | 2 | 8 | 5 |
| v6.1 v5.1-net | 6 % | **1/5** | 4/15 | 9.0 | 2 | 9 | 5 |
| v6.2 wide+side+anti-place | 6 % | **0/5** | 2/15 | 15.9 | 3 | 9 | 5 |
| v6.3 control | 6 % | **0/5** | 1/15 | 13.0 | 2 | 8 | 5 |
| v6.0 wide | 7 % | **3/5** | 11/15 | 7.5 | 1 | 7 | 5 |
| v6.1 v5.1-net | 7 % | **1/5** | 3/15 | 6.8 | 2 | 8 | 5 |
| v6.2 wide+side+anti-place | 7 % | **0/5** | 1/15 | 11.0 | 3 | 8 | 5 |
| v6.3 control | 7 % | **0/5** | 0/15 | 12.2 | 4 | 8 | 5 |
| v6.0 wide | 8 % | **3/5** | 9/15 | 2.8 | 1 | 8 | 5 |
| v6.1 v5.1-net | 8 % | **1/5** | 4/15 | 10.9 | 3 | 8 | 5 |
| v6.2 wide+side+anti-place | 8 % | **0/5** | 1/15 | 11.5 | 3 | 9 | 5 |
| v6.3 control | 8 % | **0/5** | 0/15 | 11.1 | 3 | 8 | 5 |
| v6.0 wide | safe | **4/5** | 12/15 | 2.5 | 0 | 8 | 5 |
| v6.1 v5.1-net | safe | **1/5** | 3/15 | 8.5 | 1 | 9 | 5 |
| v6.2 wide+side+anti-place | safe | **0/5** | 2/15 | 15.7 | 3 | 9 | 5 |
| v6.3 control | safe | **0/5** | 1/15 | 12.1 | 3 | 9 | 5 |

## Per road, 0 %  (laps done of 3 / seconds over / mean lap s)

| road | v6.0 wide | v6.1 v5.1-net | v6.2 wide+side+anti-place | v6.3 control |
|---|---|---|---|---|
| generated_track | 0/3 · 2.7 s (off the road, 27.4 m) | 0/3 · 4.8 s (stuck, 26.8 m) | 1/3 · 3.2 s · 8.2 (off the road, 37.1 m) | 1/3 · 4.9 s · 8.2 (off the road, 32.4 m) |
| mini_monaco | 0/3 · 0.1 s (stuck, 10.2 m) | 0/3 · 0.1 s (stuck, 10.1 m) | 0/3 · 0.0 s (stuck, 10.4 m) | 0/3 · 0.1 s (stuck, 10.4 m) |
| roboracingleague_1 | 1/3 · 7.3 s · 15.4 (stuck, 65.5 m) | 0/3 · 3.1 s (stuck, 10.4 m) | 0/3 · 4.7 s (stuck, 35.3 m) | 0/3 · 3.0 s (stuck, 11.5 m) |
| warehouse | 0/3 · 2.6 s (stuck, 33.5 m) | 0/3 · 1.9 s (off the road, 34.6 m) | 0/3 · 3.5 s (off the road, 30.8 m) | 0/3 · 1.9 s (off the road, 15.1 m) |
| warren | 0/3 · 1.5 s (off the road, 45.8 m) | 0/3 · 1.4 s (off the road, 43.7 m) | 0/3 · 1.4 s (off the road, 44.2 m) | 0/3 · 2.1 s (off the road, 42.9 m) |

## Per road, 1 %  (laps done of 3 / seconds over / mean lap s)

| road | v6.0 wide | v6.1 v5.1-net | v6.2 wide+side+anti-place | v6.3 control |
|---|---|---|---|---|
| generated_track | 1/3 · 2.4 s · 8.2 (off the road, 36.1 m) | 1/3 · 3.0 s · 8.3 (off the road, 29.8 m) | 1/3 · 2.9 s · 8.2 (off the road, 34.1 m) | 1/3 · 4.8 s · 8.2 (off the road, 34.1 m) |
| mini_monaco | 0/3 · 0.1 s (stuck, 10.2 m) | 0/3 · 0.1 s (stuck, 10.1 m) | 0/3 · 0.0 s (stuck, 10.6 m) | 0/3 · 0.0 s (stuck, 10.3 m) |
| roboracingleague_1 | 1/3 · 9.9 s · 15.4 (stuck, 66.6 m) | 1/3 · 19.1 s · 35.1 (stuck, 74.5 m) | 0/3 · 10.9 s (stuck, 35.3 m) | 0/3 · 2.3 s (stuck, 9.0 m) |
| warehouse | 0/3 · 2.5 s (stuck, 33.5 m) | 0/3 · 2.0 s (off the road, 35.3 m) | 0/3 · 2.4 s (off the road, 26.8 m) | 0/3 · 1.9 s (off the road, 15.0 m) |
| warren | 0/3 · 1.6 s (off the road, 43.0 m) | 0/3 · 1.4 s (off the road, 43.3 m) | 0/3 · 1.4 s (off the road, 44.3 m) | 0/3 · 1.6 s (off the road, 44.3 m) |

## Per road, 2 %  (laps done of 3 / seconds over / mean lap s)

| road | v6.0 wide | v6.1 v5.1-net | v6.2 wide+side+anti-place | v6.3 control |
|---|---|---|---|---|
| generated_track | 1/3 · 4.5 s · 8.2 (stuck, 36.6 m) | 1/3 · 3.5 s · 8.4 (off the road, 30.9 m) | 1/3 · 2.9 s · 8.2 (off the road, 36.1 m) | 1/3 · 2.5 s · 8.2 (off the road, 34.0 m) |
| mini_monaco | 0/3 · 0.0 s (stuck, 10.2 m) | 0/3 · 0.0 s (stuck, 10.2 m) | 0/3 · 0.1 s (stuck, 10.6 m) | 0/3 · 0.8 s (stuck, 10.3 m) |
| roboracingleague_1 | 3/3 · 0.0 s · 15.2 | 1/3 · 5.2 s · 16.1 (stuck, 73.5 m) | 1/3 · 13.2 s · 10.1 (stuck, 59.5 m) | 0/3 · 2.9 s (stuck, 10.1 m) |
| warehouse | 0/3 · 2.5 s (stuck, 33.5 m) | 0/3 · 2.0 s (off the road, 35.4 m) | 0/3 · 1.8 s (off the road, 35.8 m) | 0/3 · 1.9 s (off the road, 15.1 m) |
| warren | 0/3 · 1.6 s (off the road, 43.0 m) | 0/3 · 1.4 s (off the road, 43.7 m) | 0/3 · 1.5 s (off the road, 44.4 m) | 0/3 · 1.4 s (off the road, 43.8 m) |

## Per road, 3 %  (laps done of 3 / seconds over / mean lap s)

| road | v6.0 wide | v6.1 v5.1-net | v6.2 wide+side+anti-place | v6.3 control |
|---|---|---|---|---|
| generated_track | 2/3 · 5.8 s · 8.4 (off the road, 83.7 m) | 0/3 · 2.9 s (off the road, 28.1 m) | 1/3 · 4.5 s · 8.3 (off the road, 34.2 m) | 1/3 · 5.0 s · 8.3 (off the road, 34.4 m) |
| mini_monaco | 0/3 · 0.4 s (stuck, 10.5 m) | 0/3 · 0.0 s (stuck, 10.3 m) | 0/3 · 0.1 s (stuck, 19.3 m) | 0/3 · 0.1 s (stuck, 10.2 m) |
| roboracingleague_1 | 3/3 · 0.0 s · 15.2 | 1/3 · 13.8 s · 16.1 (time out, 65.6 m) | 0/3 · 5.6 s (stuck, 34.9 m) | 0/3 · 14.7 s (stuck, 35.5 m) |
| warehouse | 3/3 · 2.0 s · 11.4 | 0/3 · 2.1 s (off the road, 34.2 m) | 0/3 · 5.2 s (off the road, 34.9 m) | 0/3 · 1.9 s (off the road, 15.0 m) |
| warren | 0/3 · 2.8 s (stuck, 43.0 m) | 0/3 · 1.4 s (off the road, 43.8 m) | 0/3 · 1.6 s (off the road, 44.8 m) | 0/3 · 1.8 s (off the road, 44.0 m) |

## Per road, 4 %  (laps done of 3 / seconds over / mean lap s)

| road | v6.0 wide | v6.1 v5.1-net | v6.2 wide+side+anti-place | v6.3 control |
|---|---|---|---|---|
| generated_track | 3/3 · 4.7 s · 7.9 | 0/3 · 2.9 s (off the road, 28.1 m) | 1/3 · 3.4 s · 8.4 (off the road, 37.2 m) | 1/3 · 3.4 s · 8.4 (off the road, 31.1 m) |
| mini_monaco | 0/3 · 0.0 s (stuck, 10.3 m) | 0/3 · 0.0 s (stuck, 10.2 m) | 0/3 · 0.0 s (stuck, 10.8 m) | 0/3 · 0.0 s (stuck, 10.4 m) |
| roboracingleague_1 | 3/3 · 0.0 s · 15.2 | 3/3 · 3.5 s · 16.8 | 0/3 · 8.0 s (stuck, 24.0 m) | 0/3 · 3.1 s (stuck, 9.9 m) |
| warehouse | 3/3 · 1.5 s · 11.5 | 0/3 · 5.5 s (off the road, 34.9 m) | 0/3 · 2.1 s (off the road, 15.4 m) | 0/3 · 1.9 s (off the road, 15.7 m) |
| warren | 0/3 · 3.5 s (stuck, 43.1 m) | 0/3 · 1.4 s (off the road, 45.3 m) | 0/3 · 1.6 s (off the road, 45.0 m) | 0/3 · 1.9 s (off the road, 43.8 m) |

## Per road, 5 %  (laps done of 3 / seconds over / mean lap s)

| road | v6.0 wide | v6.1 v5.1-net | v6.2 wide+side+anti-place | v6.3 control |
|---|---|---|---|---|
| generated_track | 1/3 · 2.4 s · 8.5 (off the road, 36.1 m) | 1/3 · 3.0 s · 8.7 (off the road, 28.5 m) | 1/3 · 3.4 s · 8.5 (off the road, 36.8 m) | 1/3 · 3.0 s · 8.4 (off the road, 29.4 m) |
| mini_monaco | 0/3 · 0.0 s (stuck, 10.4 m) | 0/3 · 0.0 s (stuck, 10.4 m) | 0/3 · 0.0 s (stuck, 49.1 m) | 0/3 · 0.2 s (stuck, 10.3 m) |
| roboracingleague_1 | 3/3 · 0.0 s · 15.4 | 3/3 · 0.0 s · 15.6 | 1/3 · 4.8 s · 13.2 (stuck, 59.6 m) | 0/3 · 3.0 s (stuck, 10.4 m) |
| warehouse | 3/3 · 0.0 s · 11.7 | 0/3 · 1.9 s (off the road, 35.3 m) | 0/3 · 1.8 s (off the road, 35.3 m) | 0/3 · 1.9 s (off the road, 15.1 m) |
| warren | 1/3 · 8.6 s · 13.4 (off the road, 67.8 m) | 0/3 · 1.4 s (off the road, 45.4 m) | 0/3 · 1.6 s (off the road, 45.1 m) | 0/3 · 2.0 s (off the road, 44.1 m) |

## Per road, 6 %  (laps done of 3 / seconds over / mean lap s)

| road | v6.0 wide | v6.1 v5.1-net | v6.2 wide+side+anti-place | v6.3 control |
|---|---|---|---|---|
| generated_track | 1/3 · 2.8 s · 8.3 (off the road, 44.4 m) | 0/3 · 2.7 s (off the road, 27.2 m) | 1/3 · 3.5 s · 8.6 (off the road, 37.1 m) | 1/3 · 6.0 s · 8.4 (stuck, 32.2 m) |
| mini_monaco | 0/3 · 0.0 s (stuck, 10.6 m) | 0/3 · 0.1 s (stuck, 19.3 m) | 0/3 · 2.4 s (stuck, 19.6 m) | 0/3 · 0.0 s (stuck, 10.5 m) |
| roboracingleague_1 | 3/3 · 0.0 s · 15.5 | 3/3 · 0.0 s · 15.7 | 1/3 · 5.8 s · 10.1 (stuck, 59.6 m) | 0/3 · 2.7 s (stuck, 10.1 m) |
| warehouse | 3/3 · 0.0 s · 11.8 | 1/3 · 4.7 s · 12.8 (stuck, 61.4 m) | 0/3 · 2.6 s (off the road, 15.1 m) | 0/3 · 1.9 s (off the road, 15.4 m) |
| warren | 1/3 · 6.8 s · 13.7 (off the road, 67.8 m) | 0/3 · 1.4 s (off the road, 44.4 m) | 0/3 · 1.6 s (off the road, 45.3 m) | 0/3 · 2.4 s (off the road, 43.6 m) |

## Per road, 7 %  (laps done of 3 / seconds over / mean lap s)

| road | v6.0 wide | v6.1 v5.1-net | v6.2 wide+side+anti-place | v6.3 control |
|---|---|---|---|---|
| generated_track | 3/3 · 0.5 s · 7.7 | 0/3 · 2.8 s (off the road, 27.3 m) | 1/3 · 3.4 s · 8.6 (off the road, 37.1 m) | 0/3 · 2.7 s (off the road, 27.7 m) |
| mini_monaco | 0/3 · 0.0 s (stuck, 10.3 m) | 0/3 · 0.0 s (stuck, 10.5 m) | 0/3 · 0.1 s (stuck, 19.4 m) | 0/3 · 0.1 s (stuck, 10.0 m) |
| roboracingleague_1 | 3/3 · 0.0 s · 15.5 | 3/3 · 0.0 s · 15.7 | 0/3 · 3.1 s (stuck, 25.1 m) | 0/3 · 5.2 s (off the road, 35.3 m) |
| warehouse | 3/3 · 0.0 s · 12.0 | 0/3 · 2.5 s (stuck, 33.4 m) | 0/3 · 2.6 s (off the road, 24.0 m) | 0/3 · 1.9 s (off the road, 15.0 m) |
| warren | 2/3 · 7.0 s · 13.0 (off the road, 119.2 m) | 0/3 · 1.5 s (off the road, 45.5 m) | 0/3 · 1.7 s (off the road, 45.5 m) | 0/3 · 2.2 s (off the road, 43.9 m) |

## Per road, 8 %  (laps done of 3 / seconds over / mean lap s)

| road | v6.0 wide | v6.1 v5.1-net | v6.2 wide+side+anti-place | v6.3 control |
|---|---|---|---|---|
| generated_track | 0/3 · 2.8 s (off the road, 28.1 m) | 0/3 · 4.7 s (off the road, 27.2 m) | 1/3 · 3.3 s · 8.7 (off the road, 34.0 m) | 0/3 · 2.9 s (off the road, 27.4 m) |
| mini_monaco | 0/3 · 0.0 s (stuck, 10.4 m) | 0/3 · 0.7 s (stuck, 19.4 m) | 0/3 · 1.9 s (stuck, 22.4 m) | 0/3 · 0.0 s (stuck, 10.5 m) |
| roboracingleague_1 | 3/3 · 0.0 s · 15.7 | 3/3 · 0.0 s · 15.8 | 0/3 · 2.1 s (stuck, 41.8 m) | 0/3 · 4.5 s (stuck, 35.3 m) |
| warehouse | 3/3 · 0.0 s · 12.2 | 1/3 · 3.8 s · 13.1 (off the road, 61.7 m) | 0/3 · 2.4 s (off the road, 35.3 m) | 0/3 · 1.9 s (off the road, 15.3 m) |
| warren | 3/3 · 0.0 s · 12.7 | 0/3 · 1.8 s (off the road, 43.0 m) | 0/3 · 1.8 s (off the road, 45.2 m) | 0/3 · 1.9 s (off the road, 43.7 m) |

## Per road, safe  (laps done of 3 / seconds over / mean lap s)

| road | v6.0 wide | v6.1 v5.1-net | v6.2 wide+side+anti-place | v6.3 control |
|---|---|---|---|---|
| generated_track | 3/3 · 2.5 s · 7.8 | 0/3 · 3.0 s (off the road, 28.3 m) | 1/3 · 3.8 s · 8.6 (off the road, 33.9 m) | 1/3 · 2.5 s · 8.6 (off the road, 36.7 m) |
| mini_monaco | 0/3 · 0.0 s (stuck, 10.5 m) | 0/3 · 0.1 s (stuck, 19.4 m) | 0/3 · 0.2 s (stuck, 19.8 m) | 0/3 · 0.0 s (stuck, 10.2 m) |
| roboracingleague_1 | 3/3 · 0.0 s · 15.6 | 3/3 · 0.0 s · 15.9 | 1/3 · 8.3 s · 21.4 (stuck, 59.6 m) | 0/3 · 5.8 s (stuck, 35.2 m) |
| warehouse | 3/3 · 0.0 s · 12.1 | 0/3 · 2.5 s (stuck, 33.5 m) | 0/3 · 1.6 s (off the road, 35.3 m) | 0/3 · 1.9 s (off the road, 15.3 m) |
| warren | 3/3 · 0.0 s · 12.6 | 0/3 · 2.9 s (stuck, 43.0 m) | 0/3 · 1.7 s (off the road, 43.8 m) | 0/3 · 1.9 s (off the road, 43.5 m) |
