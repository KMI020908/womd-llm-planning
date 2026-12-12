# CV / CTRV: diagnostic open-loop run

First 30 records of one training and one validation shard; not a final benchmark or holdout.
No training, no hyperparameter tuning, no closed-loop simulation.

training / ctrv: ADE=1.8076729827163078 m (n=30), FDE@5s=5.378790582768128 m (n=30), invalid=0.0, median planner latency=0.1130205 ms.
training / cv: ADE=1.9109100043955625 m (n=30), FDE@5s=5.569419362352141 m (n=30), invalid=0.0, median planner latency=0.0658675 ms.
validation / ctrv: ADE=2.535549330419386 m (n=30), FDE@5s=6.959369788426873 m (n=30), invalid=0.0, median planner latency=0.112569 ms.
validation / cv: ADE=2.512831557154583 m (n=30), FDE@5s=6.716022420158676 m (n=30), invalid=0.0, median planner latency=0.0660905 ms.

ADE is averaged within each valid scenario, then equally across scenarios.
Missing fixed-time target -> missing metric, never the last valid point.
Latency excludes IO, preprocessing and scoring; CPU timings depend on the runtime.
No significance claim or direct comparison with published EMMA numbers.
