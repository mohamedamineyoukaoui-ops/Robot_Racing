# v6 live tests on the 16 validation roads (never trained on), checkpoints s1

Each run: 3 laps asked. **laps** = laps done out of 3; **over** = seconds with 3+ wheels over the line; **lap** = mean lap time of the completed laps.

## Overall

| model | mode | roads finished (3/3) | laps done (of 3 per road) | seconds over the line | off the road | mean delay ms | runs |
|---|---|---|---|---|---|---|---|
| v6.0 wide | 0 % | **0/5** | 1/15 | 13.0 | 2 | 8 | 5 |
| v6.1 v5.1-net | 0 % | **0/5** | 2/15 | 16.0 | 2 | 8 | 5 |
| v6.2 wide+side+anti-place | 0 % | **0/5** | 1/15 | 10.8 | 2 | 8 | 5 |
| v6.3 control | 0 % | **0/5** | 2/15 | 16.7 | 2 | 7 | 5 |
| v6.0 wide | 1 % | **1/5** | 3/15 | 6.0 | 3 | 8 | 5 |
| v6.1 v5.1-net | 1 % | **0/5** | 2/15 | 19.3 | 1 | 8 | 5 |
| v6.2 wide+side+anti-place | 1 % | **0/5** | 1/15 | 11.7 | 4 | 8 | 5 |
| v6.3 control | 1 % | **0/5** | 1/15 | 19.2 | 1 | 8 | 5 |
| v6.0 wide | 2 % | **1/5** | 3/15 | 8.6 | 3 | 8 | 5 |
| v6.1 v5.1-net | 2 % | **0/5** | 3/15 | 20.0 | 3 | 8 | 5 |
| v6.2 wide+side+anti-place | 2 % | **0/5** | 1/15 | 10.0 | 3 | 9 | 5 |
| v6.3 control | 2 % | **0/5** | 3/15 | 11.1 | 2 | 8 | 5 |
| v6.0 wide | 3 % | **1/5** | 5/15 | 13.8 | 3 | 8 | 5 |
| v6.1 v5.1-net | 3 % | **0/5** | 4/15 | 17.6 | 3 | 8 | 5 |
| v6.2 wide+side+anti-place | 3 % | **0/5** | 2/15 | 12.8 | 4 | 8 | 5 |
| v6.3 control | 3 % | **1/5** | 4/15 | 8.0 | 2 | 9 | 5 |
| v6.0 wide | 4 % | **2/5** | 6/15 | 5.5 | 1 | 7 | 5 |
| v6.1 v5.1-net | 4 % | **2/5** | 6/15 | 10.3 | 2 | 8 | 5 |
| v6.2 wide+side+anti-place | 4 % | **0/5** | 0/15 | 9.1 | 3 | 9 | 5 |
| v6.3 control | 4 % | **1/5** | 3/15 | 10.8 | 1 | 9 | 5 |
| v6.0 wide | 5 % | **2/5** | 7/15 | 11.2 | 2 | 8 | 5 |
| v6.1 v5.1-net | 5 % | **1/5** | 4/15 | 10.4 | 2 | 8 | 5 |
| v6.2 wide+side+anti-place | 5 % | **0/5** | 1/15 | 9.7 | 2 | 8 | 5 |
| v6.3 control | 5 % | **1/5** | 4/15 | 8.9 | 2 | 8 | 5 |
| v6.0 wide | 6 % | **2/5** | 7/15 | 9.8 | 2 | 7 | 5 |
| v6.1 v5.1-net | 6 % | **1/5** | 4/15 | 12.6 | 2 | 8 | 5 |
| v6.2 wide+side+anti-place | 6 % | **0/5** | 1/15 | 8.0 | 3 | 8 | 5 |
| v6.3 control | 6 % | **1/5** | 5/15 | 12.8 | 1 | 8 | 5 |
| v6.0 wide | 7 % | **2/5** | 8/15 | 9.2 | 2 | 8 | 5 |
| v6.1 v5.1-net | 7 % | **2/5** | 8/15 | 9.3 | 2 | 7 | 5 |
| v6.2 wide+side+anti-place | 7 % | **0/5** | 1/15 | 8.7 | 3 | 7 | 5 |
| v6.3 control | 7 % | **1/5** | 4/15 | 25.2 | 2 | 8 | 5 |
| v6.0 wide | 8 % | **3/5** | 9/15 | 1.9 | 1 | 9 | 5 |
| v6.1 v5.1-net | 8 % | **2/5** | 6/15 | 3.6 | 2 | 9 | 5 |
| v6.2 wide+side+anti-place | 8 % | **0/5** | 1/15 | 12.3 | 2 | 8 | 5 |
| v6.3 control | 8 % | **1/5** | 4/15 | 10.2 | 1 | 8 | 5 |
| v6.0 wide | safe | **2/5** | 7/15 | 7.0 | 2 | 8 | 5 |
| v6.1 v5.1-net | safe | **1/5** | 6/15 | 9.1 | 2 | 8 | 5 |
| v6.2 wide+side+anti-place | safe | **0/5** | 2/15 | 9.5 | 2 | 7 | 5 |
| v6.3 control | safe | **1/5** | 5/15 | 21.5 | 1 | 9 | 5 |

## Per road, 0 %  (laps done of 3 / seconds over / mean lap s)

| road | v6.0 wide | v6.1 v5.1-net | v6.2 wide+side+anti-place | v6.3 control |
|---|---|---|---|---|
| generated_track | 0/3 · 1.4 s (off the road, 22.0 m) | 1/3 · 6.4 s · 8.3 (off the road, 43.7 m) | 1/3 · 3.0 s · 8.4 (off the road, 28.5 m) | 1/3 · 1.8 s · 8.1 (off the road, 36.6 m) |
| mini_monaco | 0/3 · 0.7 s (stuck, 10.3 m) | 0/3 · 0.0 s (stuck, 10.0 m) | 0/3 · 0.1 s (stuck, 10.1 m) | 0/3 · 0.1 s (stuck, 10.1 m) |
| roboracingleague_1 | 1/3 · 6.8 s · 15.4 (stuck, 60.7 m) | 0/3 · 3.5 s (stuck, 11.3 m) | 0/3 · 2.8 s (stuck, 9.9 m) | 1/3 · 8.6 s · 15.3 (stuck, 70.8 m) |
| warehouse | 0/3 · 1.4 s (off the road, 34.1 m) | 1/3 · 4.6 s · 12.3 (stuck, 61.4 m) | 0/3 · 2.4 s (stuck, 14.8 m) | 0/3 · 3.4 s (stuck, 14.9 m) |
| warren | 0/3 · 2.7 s (stuck, 43.0 m) | 0/3 · 1.4 s (off the road, 43.1 m) | 0/3 · 2.5 s (off the road, 42.7 m) | 0/3 · 2.9 s (off the road, 43.3 m) |

## Per road, 1 %  (laps done of 3 / seconds over / mean lap s)

| road | v6.0 wide | v6.1 v5.1-net | v6.2 wide+side+anti-place | v6.3 control |
|---|---|---|---|---|
| generated_track | 0/3 · 2.7 s (off the road, 27.7 m) | 1/3 · 6.0 s · 8.3 (stuck, 32.2 m) | 1/3 · 2.9 s · 8.4 (off the road, 28.5 m) | 0/3 · 5.2 s (stuck, 26.9 m) |
| mini_monaco | 0/3 · 0.0 s (stuck, 10.3 m) | 0/3 · 1.8 s (stuck, 10.2 m) | 0/3 · 0.1 s (stuck, 10.0 m) | 0/3 · 0.1 s (stuck, 10.1 m) |
| roboracingleague_1 | 3/3 · 0.0 s · 15.2 | 0/3 · 3.1 s (stuck, 10.5 m) | 0/3 · 3.8 s (off the road, 10.5 m) | 1/3 · 7.7 s · 15.2 (stuck, 65.4 m) |
| warehouse | 0/3 · 1.4 s (off the road, 35.2 m) | 1/3 · 4.0 s · 12.3 (off the road, 61.6 m) | 0/3 · 2.3 s (off the road, 16.5 m) | 0/3 · 3.4 s (stuck, 14.8 m) |
| warren | 0/3 · 1.9 s (off the road, 43.0 m) | 0/3 · 4.4 s (stuck, 43.4 m) | 0/3 · 2.6 s (off the road, 41.6 m) | 0/3 · 2.9 s (off the road, 45.6 m) |

## Per road, 2 %  (laps done of 3 / seconds over / mean lap s)

| road | v6.0 wide | v6.1 v5.1-net | v6.2 wide+side+anti-place | v6.3 control |
|---|---|---|---|---|
| generated_track | 0/3 · 2.6 s (off the road, 26.3 m) | 2/3 · 9.2 s · 8.4 (off the road, 65.4 m) | 1/3 · 3.0 s · 8.4 (off the road, 28.6 m) | 1/3 · 2.1 s · 8.3 (off the road, 37.1 m) |
| mini_monaco | 0/3 · 0.1 s (stuck, 10.5 m) | 0/3 · 0.1 s (stuck, 10.1 m) | 0/3 · 0.1 s (stuck, 10.1 m) | 0/3 · 0.0 s (stuck, 10.2 m) |
| roboracingleague_1 | 3/3 · 0.0 s · 15.2 | 0/3 · 2.2 s (stuck, 9.0 m) | 0/3 · 2.9 s (stuck, 10.4 m) | 2/3 · 2.8 s · 15.1 (stuck, 105.9 m) |
| warehouse | 0/3 · 1.4 s (off the road, 36.1 m) | 1/3 · 5.5 s · 12.2 (off the road, 81.8 m) | 0/3 · 1.3 s (off the road, 35.6 m) | 0/3 · 3.2 s (stuck, 14.8 m) |
| warren | 0/3 · 4.5 s (off the road, 43.7 m) | 0/3 · 3.0 s (off the road, 46.6 m) | 0/3 · 2.8 s (off the road, 43.4 m) | 0/3 · 3.0 s (off the road, 45.0 m) |

## Per road, 3 %  (laps done of 3 / seconds over / mean lap s)

| road | v6.0 wide | v6.1 v5.1-net | v6.2 wide+side+anti-place | v6.3 control |
|---|---|---|---|---|
| generated_track | 0/3 · 2.5 s (off the road, 26.3 m) | 0/3 · 1.9 s (off the road, 21.5 m) | 1/3 · 3.0 s · 8.7 (off the road, 28.5 m) | 1/3 · 1.8 s · 8.2 (off the road, 37.0 m) |
| mini_monaco | 0/3 · 0.6 s (stuck, 10.3 m) | 0/3 · 0.0 s (stuck, 10.1 m) | 0/3 · 0.5 s (stuck, 10.3 m) | 0/3 · 0.1 s (stuck, 10.2 m) |
| roboracingleague_1 | 3/3 · 1.8 s · 22.6 | 2/3 · 6.3 s · 14.4 (stuck, 132.3 m) | 1/3 · 5.0 s · 12.8 (off the road, 59.4 m) | 3/3 · 0.0 s · 15.0 |
| warehouse | 0/3 · 1.6 s (off the road, 34.8 m) | 2/3 · 5.7 s · 11.8 (off the road, 128.3 m) | 0/3 · 1.3 s (off the road, 35.7 m) | 0/3 · 3.1 s (stuck, 14.8 m) |
| warren | 2/3 · 7.3 s · 12.4 (off the road, 117.8 m) | 0/3 · 3.7 s (off the road, 45.2 m) | 0/3 · 2.9 s (off the road, 44.2 m) | 0/3 · 3.0 s (off the road, 44.7 m) |

## Per road, 4 %  (laps done of 3 / seconds over / mean lap s)

| road | v6.0 wide | v6.1 v5.1-net | v6.2 wide+side+anti-place | v6.3 control |
|---|---|---|---|---|
| generated_track | 0/3 · 1.4 s (off the road, 22.1 m) | 0/3 · 1.9 s (off the road, 21.4 m) | 0/3 · 2.5 s (off the road, 25.8 m) | 0/3 · 4.6 s (time out, 26.8 m) |
| mini_monaco | 0/3 · 0.1 s (stuck, 11.0 m) | 0/3 · 0.0 s (stuck, 10.0 m) | 0/3 · 0.0 s (stuck, 10.2 m) | 0/3 · 0.0 s (stuck, 10.2 m) |
| roboracingleague_1 | 3/3 · 0.0 s · 15.2 | 3/3 · 7.0 s · 21.3 | 0/3 · 2.6 s (stuck, 10.4 m) | 3/3 · 0.0 s · 15.0 |
| warehouse | 0/3 · 2.5 s (stuck, 33.4 m) | 3/3 · 0.0 s · 11.7 | 0/3 · 1.4 s (off the road, 34.1 m) | 0/3 · 3.1 s (stuck, 14.8 m) |
| warren | 3/3 · 1.4 s · 12.2 | 0/3 · 1.5 s (off the road, 42.8 m) | 0/3 · 2.6 s (off the road, 43.4 m) | 0/3 · 3.0 s (off the road, 45.1 m) |

## Per road, 5 %  (laps done of 3 / seconds over / mean lap s)

| road | v6.0 wide | v6.1 v5.1-net | v6.2 wide+side+anti-place | v6.3 control |
|---|---|---|---|---|
| generated_track | 0/3 · 1.5 s (off the road, 22.4 m) | 0/3 · 1.9 s (off the road, 21.1 m) | 1/3 · 2.8 s · 8.3 (stuck, 34.0 m) | 1/3 · 2.7 s · 8.6 (off the road, 37.1 m) |
| mini_monaco | 0/3 · 0.1 s (stuck, 19.5 m) | 0/3 · 0.0 s (stuck, 10.2 m) | 0/3 · 0.4 s (stuck, 10.3 m) | 0/3 · 0.1 s (stuck, 10.2 m) |
| roboracingleague_1 | 3/3 · 0.0 s · 15.2 | 1/3 · 6.8 s · 12.9 (time out, 83.8 m) | 0/3 · 2.5 s (stuck, 10.5 m) | 3/3 · 0.0 s · 15.2 |
| warehouse | 3/3 · 3.1 s · 12.4 | 3/3 · 0.0 s · 11.8 | 0/3 · 1.4 s (off the road, 34.3 m) | 0/3 · 3.0 s (stuck, 14.8 m) |
| warren | 1/3 · 6.5 s · 13.6 (off the road, 66.6 m) | 0/3 · 1.6 s (off the road, 42.4 m) | 0/3 · 2.6 s (off the road, 43.5 m) | 0/3 · 3.1 s (off the road, 43.0 m) |

## Per road, 6 %  (laps done of 3 / seconds over / mean lap s)

| road | v6.0 wide | v6.1 v5.1-net | v6.2 wide+side+anti-place | v6.3 control |
|---|---|---|---|---|
| generated_track | 0/3 · 1.4 s (off the road, 21.3 m) | 0/3 · 3.4 s (off the road, 27.7 m) | 1/3 · 1.4 s · 8.4 (off the road, 37.6 m) | 1/3 · 2.5 s · 8.4 (stuck, 33.9 m) |
| mini_monaco | 0/3 · 0.3 s (stuck, 11.0 m) | 0/3 · 0.0 s (stuck, 10.2 m) | 0/3 · 0.0 s (stuck, 10.5 m) | 0/3 · 0.1 s (stuck, 10.1 m) |
| roboracingleague_1 | 3/3 · 0.0 s · 15.2 | 1/3 · 3.0 s · 16.3 (stuck, 83.9 m) | 0/3 · 2.6 s (stuck, 10.5 m) | 3/3 · 0.0 s · 15.2 |
| warehouse | 3/3 · 1.5 s · 12.3 | 3/3 · 0.0 s · 12.0 | 0/3 · 1.4 s (off the road, 35.2 m) | 0/3 · 3.0 s (stuck, 14.8 m) |
| warren | 1/3 · 6.5 s · 13.8 (off the road, 66.6 m) | 0/3 · 6.2 s (off the road, 43.8 m) | 0/3 · 2.5 s (off the road, 43.2 m) | 1/3 · 7.2 s · 13.8 (off the road, 94.5 m) |

## Per road, 7 %  (laps done of 3 / seconds over / mean lap s)

| road | v6.0 wide | v6.1 v5.1-net | v6.2 wide+side+anti-place | v6.3 control |
|---|---|---|---|---|
| generated_track | 0/3 · 2.5 s (off the road, 26.2 m) | 2/3 · 6.1 s · 7.9 (off the road, 64.9 m) | 1/3 · 1.6 s · 8.5 (off the road, 36.1 m) | 1/3 · 3.6 s · 8.8 (off the road, 36.8 m) |
| mini_monaco | 0/3 · 2.2 s (stuck, 19.5 m) | 0/3 · 0.1 s (stuck, 10.2 m) | 0/3 · 0.0 s (stuck, 10.5 m) | 0/3 · 0.0 s (stuck, 10.2 m) |
| roboracingleague_1 | 3/3 · 0.0 s · 15.3 | 3/3 · 1.6 s · 25.8 | 0/3 · 3.0 s (stuck, 33.8 m) | 3/3 · 0.0 s · 15.3 |
| warehouse | 3/3 · 0.0 s · 12.5 | 3/3 · 0.0 s · 12.2 | 0/3 · 1.4 s (off the road, 36.2 m) | 0/3 · 3.1 s (stuck, 14.8 m) |
| warren | 2/3 · 4.5 s · 13.2 (off the road, 117.3 m) | 0/3 · 1.6 s (off the road, 42.5 m) | 0/3 · 2.6 s (off the road, 43.8 m) | 0/3 · 18.4 s (off the road, 43.5 m) |

## Per road, 8 %  (laps done of 3 / seconds over / mean lap s)

| road | v6.0 wide | v6.1 v5.1-net | v6.2 wide+side+anti-place | v6.3 control |
|---|---|---|---|---|
| generated_track | 0/3 · 1.4 s (off the road, 21.4 m) | 0/3 · 2.0 s (off the road, 21.7 m) | 1/3 · 3.5 s · 8.6 (off the road, 56.0 m) | 1/3 · 3.3 s · 8.6 (stuck, 36.1 m) |
| mini_monaco | 0/3 · 0.5 s (stuck, 19.4 m) | 0/3 · 0.0 s (stuck, 10.5 m) | 0/3 · 0.8 s (stuck, 48.9 m) | 0/3 · 0.1 s (stuck, 10.4 m) |
| roboracingleague_1 | 3/3 · 0.0 s · 15.5 | 3/3 · 0.0 s · 15.8 | 0/3 · 3.2 s (stuck, 34.2 m) | 3/3 · 0.0 s · 15.4 |
| warehouse | 3/3 · 0.0 s · 12.8 | 3/3 · 0.0 s · 12.4 | 0/3 · 2.5 s (stuck, 33.5 m) | 0/3 · 3.4 s (stuck, 14.8 m) |
| warren | 3/3 · 0.0 s · 13.2 | 0/3 · 1.6 s (off the road, 42.5 m) | 0/3 · 2.1 s (off the road, 44.2 m) | 0/3 · 3.5 s (off the road, 43.5 m) |

## Per road, safe  (laps done of 3 / seconds over / mean lap s)

| road | v6.0 wide | v6.1 v5.1-net | v6.2 wide+side+anti-place | v6.3 control |
|---|---|---|---|---|
| generated_track | 0/3 · 2.4 s (off the road, 25.3 m) | 1/3 · 4.1 s · 8.6 (off the road, 55.8 m) | 1/3 · 2.4 s · 8.6 (stuck, 34.0 m) | 1/3 · 3.9 s · 8.6 (stuck, 34.4 m) |
| mini_monaco | 0/3 · 0.1 s (stuck, 10.5 m) | 0/3 · 0.0 s (stuck, 10.5 m) | 0/3 · 0.1 s (stuck, 10.6 m) | 0/3 · 0.6 s (stuck, 10.3 m) |
| roboracingleague_1 | 3/3 · 0.0 s · 15.3 | 2/3 · 3.4 s · 15.9 (time out, 132.5 m) | 1/3 · 3.0 s · 15.7 (stuck, 57.7 m) | 3/3 · 0.1 s · 15.4 |
| warehouse | 3/3 · 0.0 s · 12.6 | 3/3 · 0.0 s · 12.3 | 0/3 · 1.6 s (off the road, 34.8 m) | 0/3 · 3.5 s (stuck, 14.9 m) |
| warren | 1/3 · 4.6 s · 14.0 (off the road, 66.1 m) | 0/3 · 1.6 s (off the road, 42.6 m) | 0/3 · 2.5 s (off the road, 43.6 m) | 1/3 · 13.4 s · 13.8 (off the road, 94.2 m) |
