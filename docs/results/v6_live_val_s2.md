# v6 live tests on the 16 validation roads (never trained on), checkpoints s2

Each run: 3 laps asked. **laps** = laps done out of 3; **over** = seconds with 3+ wheels over the line; **lap** = mean lap time of the completed laps.

## Overall

| model | mode | roads finished (3/3) | laps done (of 3 per road) | seconds over the line | off the road | mean delay ms | runs |
|---|---|---|---|---|---|---|---|
| v6.0 wide | 3 % | **13/16** | 41/48 | 13.8 | 3 | 10 | 16 |
| v6.1 v5.1-net | 3 % | **10/16** | 34/48 | 25.9 | 6 | 9 | 16 |
| v6.2 wide+side+anti-place | 3 % | **9/16** | 31/48 | 43.5 | 7 | 9 | 16 |
| v6.3 control | 3 % | **11/16** | 35/48 | 36.4 | 4 | 9 | 16 |
| v6.0 wide | safe | **10/16** | 34/48 | 20.8 | 6 | 11 | 16 |
| v6.1 v5.1-net | safe | **11/16** | 37/48 | 35.6 | 5 | 9 | 16 |
| v6.2 wide+side+anti-place | safe | **9/16** | 29/48 | 43.4 | 7 | 10 | 16 |
| v6.3 control | safe | **12/16** | 38/48 | 41.5 | 4 | 8 | 16 |

## Per road, 3 %  (laps done of 3 / seconds over / mean lap s)

| road | v6.0 wide | v6.1 v5.1-net | v6.2 wide+side+anti-place | v6.3 control |
|---|---|---|---|---|
| gtrack2 | 3/3 · 0.0 s · 7.0 | 3/3 · 0.0 s · 7.0 | 3/3 · 1.9 s · 6.9 | 3/3 · 0.0 s · 7.3 |
| mix12 | 3/3 · 1.6 s · 14.4 | 1/3 · 3.0 s · 15.5 (off the road, 65.4 m) | 1/3 · 1.4 s · 14.8 (off the road, 81.2 m) | 3/3 · 2.6 s · 14.7 |
| mix18 | 0/3 · 1.3 s (off the road, 42.7 m) | 0/3 · 1.4 s (off the road, 45.2 m) | 0/3 · 1.3 s (off the road, 44.5 m) | 0/3 · 1.3 s (off the road, 43.2 m) |
| mix26 | 3/3 · 0.0 s · 10.5 | 3/3 · 0.0 s · 10.5 | 3/3 · 0.0 s · 10.6 | 3/3 · 0.0 s · 10.8 |
| mix38 | 3/3 · 2.7 s · 10.6 | 3/3 · 1.0 s · 10.5 | 3/3 · 13.1 s · 11.0 | 3/3 · 0.0 s · 10.5 |
| mix46 | 3/3 · 0.0 s · 16.1 | 3/3 · 0.0 s · 15.9 | 3/3 · 2.0 s · 16.1 | 3/3 · 0.4 s · 16.2 |
| mix60 | 3/3 · 1.3 s · 19.3 | 1/3 · 11.3 s · 19.6 (off the road, 145.7 m) | 3/3 · 4.0 s · 19.2 | 1/3 · 4.0 s · 19.6 (time out, 123.4 m) |
| mix62 | 3/3 · 1.2 s · 15.5 | 0/3 · 1.4 s (off the road, 36.7 m) | 0/3 · 1.9 s (off the road, 61.6 m) | 0/3 · 12.8 s (off the road, 61.9 m) |
| mix63 | 3/3 · 0.0 s · 18.8 | 3/3 · 0.0 s · 18.9 | 1/3 · 6.8 s · 19.2 (off the road, 80.6 m) | 3/3 · 0.0 s · 18.8 |
| mix71 | 1/3 · 3.5 s · 11.8 (off the road, 68.1 m) | 1/3 · 3.0 s · 11.7 (off the road, 62.9 m) | 1/3 · 4.4 s · 11.8 (off the road, 68.2 m) | 3/3 · 9.0 s · 10.8 |
| mix8 | 1/3 · 2.2 s · 13.4 (off the road, 60.7 m) | 1/3 · 1.8 s · 13.6 (off the road, 58.9 m) | 1/3 · 2.0 s · 13.5 (off the road, 63.6 m) | 1/3 · 2.3 s · 13.4 (off the road, 62.4 m) |
| mix9 | 3/3 · 0.0 s · 8.5 | 3/3 · 2.4 s · 8.5 | 0/3 · 1.4 s (off the road, 30.6 m) | 3/3 · 0.0 s · 8.7 |
| rrl3 | 3/3 · 0.0 s · 14.6 | 3/3 · 0.6 s · 14.5 | 3/3 · 0.1 s · 14.5 | 3/3 · 0.7 s · 14.3 |
| tight1 | 3/3 · 0.0 s · 12.4 | 3/3 · 0.0 s · 12.3 | 3/3 · 3.1 s · 11.0 | 0/3 · 3.2 s (off the road, 31.8 m) |
| warehouse3 | 3/3 · 0.0 s · 9.9 | 3/3 · 0.0 s · 9.8 | 3/3 · 0.0 s · 9.9 | 3/3 · 0.0 s · 9.8 |
| warren3 | 3/3 · 0.0 s · 10.6 | 3/3 · 0.0 s · 10.5 | 3/3 · 0.0 s · 10.6 | 3/3 · 0.0 s · 10.4 |

## Per road, safe  (laps done of 3 / seconds over / mean lap s)

| road | v6.0 wide | v6.1 v5.1-net | v6.2 wide+side+anti-place | v6.3 control |
|---|---|---|---|---|
| gtrack2 | 3/3 · 0.0 s · 7.2 | 3/3 · 0.0 s · 7.2 | 3/3 · 0.0 s · 7.1 | 3/3 · 0.0 s · 7.0 |
| mix12 | 1/3 · 2.9 s · 15.9 (off the road, 64.6 m) | 1/3 · 3.0 s · 16.1 (off the road, 64.4 m) | 1/3 · 1.6 s · 15.3 (off the road, 81.6 m) | 1/3 · 3.0 s · 16.2 (off the road, 64.6 m) |
| mix18 | 0/3 · 1.3 s (off the road, 42.6 m) | 0/3 · 1.4 s (off the road, 45.1 m) | 0/3 · 1.4 s (off the road, 44.4 m) | 0/3 · 1.4 s (off the road, 43.7 m) |
| mix26 | 3/3 · 0.0 s · 11.0 | 3/3 · 0.0 s · 10.9 | 3/3 · 0.0 s · 11.0 | 3/3 · 0.0 s · 11.3 |
| mix38 | 3/3 · 2.5 s · 10.8 | 3/3 · 3.1 s · 10.9 | 3/3 · 13.4 s · 11.5 | 3/3 · 2.8 s · 10.9 |
| mix46 | 3/3 · 0.0 s · 16.7 | 3/3 · 0.0 s · 16.4 | 3/3 · 0.0 s · 16.5 | 3/3 · 0.0 s · 16.7 |
| mix60 | 0/3 · 3.1 s (off the road, 45.0 m) | 2/3 · 15.8 s · 20.7 (off the road, 220.5 m) | 0/3 · 7.3 s (off the road, 51.2 m) | 3/3 · 8.7 s · 20.3 |
| mix62 | 0/3 · 1.9 s (off the road, 61.4 m) | 0/3 · 1.5 s (off the road, 36.6 m) | 0/3 · 1.9 s (off the road, 65.5 m) | 0/3 · 8.9 s (off the road, 61.8 m) |
| mix63 | 3/3 · 0.0 s · 19.5 | 3/3 · 0.0 s · 19.6 | 0/3 · 1.8 s (off the road, 52.7 m) | 3/3 · 0.0 s · 19.4 |
| mix71 | 1/3 · 3.6 s · 12.1 (off the road, 68.1 m) | 1/3 · 3.1 s · 12.1 (off the road, 62.8 m) | 3/3 · 7.2 s · 11.3 | 3/3 · 9.2 s · 11.1 |
| mix8 | 2/3 · 4.6 s · 13.4 (off the road, 112.5 m) | 3/3 · 4.0 s · 13.4 | 1/3 · 2.2 s · 13.9 (off the road, 63.1 m) | 1/3 · 2.5 s · 13.8 (off the road, 62.1 m) |
| mix9 | 3/3 · 0.8 s · 9.0 | 3/3 · 3.6 s · 9.0 | 0/3 · 1.4 s (off the road, 30.3 m) | 3/3 · 0.0 s · 9.1 |
| rrl3 | 3/3 · 0.0 s · 15.1 | 3/3 · 0.0 s · 14.9 | 3/3 · 1.9 s · 14.8 | 3/3 · 0.0 s · 14.8 |
| tight1 | 3/3 · 0.0 s · 12.9 | 3/3 · 0.0 s · 12.7 | 3/3 · 3.2 s · 11.7 | 3/3 · 5.3 s · 13.7 |
| warehouse3 | 3/3 · 0.0 s · 10.3 | 3/3 · 0.0 s · 10.2 | 3/3 · 0.0 s · 10.3 | 3/3 · 0.0 s · 10.3 |
| warren3 | 3/3 · 0.0 s · 10.9 | 3/3 · 0.0 s · 10.9 | 3/3 · 0.0 s · 10.9 | 3/3 · 0.0 s · 10.8 |
