# v6 live tests on the 16 validation roads (never trained on), checkpoints s1

Each run: 3 laps asked. **laps** = laps done out of 3; **over** = seconds with 3+ wheels over the line; **lap** = mean lap time of the completed laps.

## Overall

| model | mode | roads finished (3/3) | laps done (of 3 per road) | seconds over the line | off the road | mean delay ms | runs |
|---|---|---|---|---|---|---|---|
| v6.0 wide | 3 % | **7/16** | 25/48 | 29.4 | 9 | 9 | 16 |
| v6.1 v5.1-net | 3 % | **8/16** | 27/48 | 32.8 | 8 | 9 | 16 |
| v6.2 wide+side+anti-place | 3 % | **6/16** | 21/48 | 23.1 | 10 | 9 | 16 |
| v6.3 control | 3 % | **9/16** | 31/48 | 41.5 | 7 | 9 | 16 |
| v6.0 wide | safe | **9/16** | 31/48 | 28.4 | 7 | 10 | 16 |
| v6.1 v5.1-net | safe | **9/16** | 29/48 | 19.8 | 7 | 10 | 16 |
| v6.2 wide+side+anti-place | safe | **7/16** | 25/48 | 34.6 | 9 | 10 | 16 |
| v6.3 control | safe | **10/16** | 34/48 | 32.2 | 6 | 11 | 16 |

## Per road, 3 %  (laps done of 3 / seconds over / mean lap s)

| road | v6.0 wide | v6.1 v5.1-net | v6.2 wide+side+anti-place | v6.3 control |
|---|---|---|---|---|
| gtrack2 | 3/3 · 0.0 s · 7.0 | 3/3 · 0.0 s · 6.9 | 3/3 · 0.0 s · 7.0 | 3/3 · 0.0 s · 6.9 |
| mix12 | 0/3 · 1.5 s (off the road, 58.9 m) | 0/3 · 1.8 s (off the road, 59.5 m) | 0/3 · 1.9 s (off the road, 59.8 m) | 1/3 · 3.1 s · 15.6 (off the road, 64.6 m) |
| mix18 | 0/3 · 1.2 s (off the road, 44.0 m) | 0/3 · 1.9 s (off the road, 47.8 m) | 0/3 · 1.4 s (off the road, 44.4 m) | 0/3 · 1.4 s (off the road, 44.6 m) |
| mix26 | 3/3 · 0.0 s · 10.4 | 3/3 · 0.0 s · 10.5 | 3/3 · 0.5 s · 10.2 | 3/3 · 0.0 s · 10.4 |
| mix38 | 2/3 · 3.5 s · 10.6 (off the road, 121.5 m) | 3/3 · 4.8 s · 10.6 | 0/3 · 1.9 s (off the road, 33.6 m) | 3/3 · 6.5 s · 11.3 |
| mix46 | 3/3 · 0.0 s · 15.8 | 3/3 · 9.3 s · 15.9 | 3/3 · 0.0 s · 16.0 | 3/3 · 0.0 s · 15.9 |
| mix60 | 0/3 · 4.2 s (off the road, 48.8 m) | 1/3 · 4.8 s · 19.6 (off the road, 129.2 m) | 0/3 · 2.1 s (off the road, 46.7 m) | 0/3 · 5.7 s (off the road, 48.9 m) |
| mix62 | 0/3 · 1.4 s (off the road, 36.2 m) | 0/3 · 1.3 s (off the road, 35.0 m) | 0/3 · 1.4 s (off the road, 35.8 m) | 0/3 · 1.4 s (off the road, 35.7 m) |
| mix63 | 3/3 · 5.5 s · 18.3 | 0/3 · 1.9 s (off the road, 55.2 m) | 1/3 · 1.9 s · 19.3 (off the road, 95.5 m) | 3/3 · 1.9 s · 18.2 |
| mix71 | 0/3 · 2.6 s (off the road, 18.5 m) | 0/3 · 2.6 s (off the road, 18.0 m) | 0/3 · 2.6 s (off the road, 24.1 m) | 1/3 · 2.3 s · 11.5 (off the road, 49.1 m) |
| mix8 | 1/3 · 2.5 s · 13.1 (off the road, 58.6 m) | 1/3 · 2.2 s · 13.5 (off the road, 62.1 m) | 1/3 · 2.6 s · 13.3 (off the road, 58.8 m) | 3/3 · 8.2 s · 12.6 |
| mix9 | 3/3 · 0.1 s · 8.6 | 3/3 · 0.0 s · 8.7 | 1/3 · 1.8 s · 9.3 (off the road, 32.5 m) | 1/3 · 3.1 s · 9.4 (off the road, 46.9 m) |
| rrl3 | 1/3 · 3.6 s · 14.9 (off the road, 69.3 m) | 1/3 · 2.1 s · 15.0 (off the road, 53.0 m) | 3/3 · 2.4 s · 13.9 | 3/3 · 4.3 s · 14.4 |
| tight1 | 0/3 · 3.1 s (off the road, 37.5 m) | 3/3 · 0.0 s · 12.4 | 0/3 · 2.8 s (off the road, 36.4 m) | 1/3 · 3.3 s · 13.0 (off the road, 38.1 m) |
| warehouse3 | 3/3 · 0.0 s · 10.0 | 3/3 · 0.0 s · 10.0 | 3/3 · 0.0 s · 9.9 | 3/3 · 0.0 s · 9.9 |
| warren3 | 3/3 · 0.0 s · 10.5 | 3/3 · 0.0 s · 10.6 | 3/3 · 0.0 s · 10.6 | 3/3 · 0.2 s · 10.6 |

## Per road, safe  (laps done of 3 / seconds over / mean lap s)

| road | v6.0 wide | v6.1 v5.1-net | v6.2 wide+side+anti-place | v6.3 control |
|---|---|---|---|---|
| gtrack2 | 3/3 · 0.0 s · 7.2 | 3/3 · 0.0 s · 7.1 | 3/3 · 0.0 s · 7.2 | 3/3 · 0.0 s · 7.1 |
| mix12 | 0/3 · 1.6 s (off the road, 59.0 m) | 0/3 · 1.8 s (off the road, 59.3 m) | 0/3 · 2.4 s (off the road, 60.8 m) | 1/3 · 3.2 s · 16.2 (off the road, 64.6 m) |
| mix18 | 0/3 · 1.3 s (off the road, 44.1 m) | 0/3 · 1.9 s (off the road, 47.5 m) | 0/3 · 1.6 s (off the road, 45.9 m) | 0/3 · 1.3 s (off the road, 44.2 m) |
| mix26 | 3/3 · 0.0 s · 10.9 | 3/3 · 0.0 s · 10.9 | 3/3 · 0.4 s · 10.7 | 3/3 · 0.0 s · 10.8 |
| mix38 | 3/3 · 1.1 s · 10.5 | 3/3 · 1.4 s · 10.7 | 0/3 · 1.8 s (off the road, 33.4 m) | 3/3 · 5.2 s · 11.3 |
| mix46 | 3/3 · 0.0 s · 16.4 | 3/3 · 2.4 s · 16.6 | 3/3 · 0.0 s · 16.6 | 3/3 · 0.0 s · 16.4 |
| mix60 | 1/3 · 2.5 s · 21.1 (off the road, 88.9 m) | 0/3 · 2.9 s (off the road, 49.3 m) | 0/3 · 1.4 s (off the road, 44.5 m) | 0/3 · 7.6 s (off the road, 24.2 m) |
| mix62 | 0/3 · 1.6 s (off the road, 37.1 m) | 0/3 · 1.4 s (off the road, 36.0 m) | 0/3 · 1.4 s (off the road, 36.4 m) | 0/3 · 1.4 s (off the road, 36.0 m) |
| mix63 | 3/3 · 6.9 s · 19.5 | 0/3 · 1.8 s (off the road, 52.3 m) | 3/3 · 9.2 s · 29.9 | 3/3 · 1.4 s · 19.3 |
| mix71 | 1/3 · 2.1 s · 12.1 (off the road, 48.5 m) | 1/3 · 3.8 s · 12.2 (off the road, 61.0 m) | 1/3 · 3.2 s · 12.2 (off the road, 68.9 m) | 1/3 · 2.1 s · 11.9 (off the road, 48.4 m) |
| mix8 | 1/3 · 2.5 s · 13.8 (off the road, 62.0 m) | 1/3 · 2.1 s · 14.0 (off the road, 62.4 m) | 1/3 · 2.9 s · 13.9 (off the road, 61.6 m) | 2/3 · 8.2 s · 13.2 (off the road, 114.0 m) |
| mix9 | 1/3 · 3.1 s · 9.9 (off the road, 37.6 m) | 3/3 · 0.0 s · 9.2 | 0/3 · 1.6 s (off the road, 31.2 m) | 3/3 · 0.0 s · 9.0 |
| rrl3 | 3/3 · 4.0 s · 16.5 | 3/3 · 0.4 s · 15.0 | 2/3 · 5.3 s · 12.1 (off the road, 128.1 m) | 3/3 · 1.2 s · 14.8 |
| tight1 | 3/3 · 1.8 s · 12.4 | 3/3 · 0.0 s · 12.9 | 3/3 · 3.4 s · 12.0 | 3/3 · 0.6 s · 12.5 |
| warehouse3 | 3/3 · 0.0 s · 10.3 | 3/3 · 0.0 s · 10.4 | 3/3 · 0.0 s · 10.3 | 3/3 · 0.0 s · 10.2 |
| warren3 | 3/3 · 0.0 s · 11.0 | 3/3 · 0.0 s · 11.1 | 3/3 · 0.0 s · 11.0 | 3/3 · 0.0 s · 11.0 |
