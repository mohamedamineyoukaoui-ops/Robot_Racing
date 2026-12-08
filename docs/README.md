# Documentation

Technical notes, merged by topic. Each note covers v5 first, then v6. The report
([`../report/DonkeySim_report_fr.pdf`](../report/DonkeySim_report_fr.pdf), French) is the short version; these notes
hold the measurements and the reasons behind each design choice.

| Note | Topic |
|---|---|
| [00_overview_and_history.md](00_overview_and_history.md) | The pipeline on one page; v1 to v6, what each version showed and what was kept |
| [01_simulator_and_tracks.md](01_simulator_and_tracks.md) | The simulator, its protocol and quirks; measuring a track |
| [02_car_model.md](02_car_model.md) | Measuring the car: steering delay, throttle, drag, brakes, grip, slide |
| [03_experts.md](03_experts.md) | The expert: minimum-time line, follower, family of slower and safe experts |
| [04_recording_and_dataset.md](04_recording_and_dataset.md) | Recording (DART-style noise, recoveries), labels, cleaning, sampling, datasets |
| [05_line_masks.md](05_line_masks.md) | Camera model, line detector, the 5-class picture mask |
| [06_augmentation.md](06_augmentation.md) | Picture changes used in training |
| [07_model_and_training.md](07_model_and_training.md) | HachamiNet (the network), the losses, the training setup, DAgger, the v6 training plan |
| [08_v6_roads.md](08_v6_roads.md) | Generating closed roads in the simulator |
| [09_testing_and_results.md](09_testing_and_results.md) | The live driving test and every result |
| [10_experiments_and_explainability.md](10_experiments_and_explainability.md) | Lab findings and explainability studies on v4 and v5 |
| [11_research_and_references.md](11_research_and_references.md) | The literature behind each decision; the v6 research |
| [12_decision_log.md](12_decision_log.md) | The decisions as they were taken, with the alternatives |
| [13_v6_explainability.md](13_v6_explainability.md) | The v5.1 studies repeated on v6.0 and v6.1 |

[results/](results/) holds every driving run, unchanged: the v5 sweep and the v6 live tests after each training
session (`v6_live_val_s<k>*`: the 16 validation roads; `v6_tracks_s<k>*`: the 5 original tracks).
[media/](media/) holds the attention videos.
