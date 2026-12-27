# Robot behaviors for Unreal Engine 5.8

Choose **Tools → KineGen (UERL) → Import ONNX Policy...** and select a file from this folder. Set **Target Mesh** on the imported asset and use the same mesh on your robot Pawn. Assign the asset under **Robot Movement → Default Behavior**. See [Blueprint setup](../README.md#blueprint).

| Behavior | Target Mesh | Test route on L_Go2Rough | Forward travel in 8 s | Lateral drift |
| --- | --- | --- | ---: | ---: |
| [G1](G1-Rough.onnx) | /Game/Robots/G1/SK_G1 | Uneven ground, row 1 column 13 | 3.58 m | 0.23 m |
| [Go2](Go2-Rough.onnx) | /Game/Robots/Go2/SK_Go2 | Descending stairs, row 4 column 1 | 2.69 m | 0.40 m |

Both behaviors need a baked HeightField covering the route. Run `UERL.CheckProject` in the editor console to verify your physics settings. Both models train with four 5 ms physics steps per control update. See [fixed physics steps in a game](../README.md#ship-in-a-win64-game) for deployment timing.

We tested these files with a 50 cm/s forward command in Windows UE 5.8.3 game mode. The table shows fixed 100 fps runs. At 50 fps, we recorded 300 control steps for G1 and 405 for Go2, both with changing 187-point height scans.

### Turning and stopping

The [map verification command](../tests/README.md#verify-a-rough-policy-on-a-baked-map) runs Stand, Forward, Turn and Stop in sequence. Each run below used `-strict` and completed 250 control steps on `/Game/Go2Rough/L_Go2Rough`.

| Model | Ground position in cm | Result |
| --- | --- | --- |
| G1 | `-ground=-2800,-2800,1` | Passed all four phases. Final speed was 33.2 cm/s, just below the 34.4 cm/s limit. |
| Go2 | `-ground=-3600,-2800,6` | Passed all four phases. Final speed was 2.1 cm/s. |
| Go2 | `-ground=-400,6800,47.048704` | Turned 40.5° on the stairs and stopped upright. Peak tilt during Stop was 18.9° and final speed was 4.2 cm/s. |

In separate game-mode tests at fixed 50 and 100 fps, Go2 stayed upright for four seconds after the stop command on the stairs. The earlier model fell on this turn. If you imported it before this change, reimport `Go2-Rough.onnx` into your policy asset.

### Packaged Go2 stair turn

In a Win64 Development build of UE 5.8.3, Go2 stayed upright for four seconds after the stop command on row 4, column 1 at fixed 50, 60 and 100 fps. At 100 fps it turned 39.7° and reached a peak tilt of 22.0° during the stop. It also passed on the neighboring stairs in column 2 at 100 fps. The previous model fell on column 2 but stayed upright on column 1 in this build.

In Development, the offscreen D3D12 run at 100 fps matched all 405 control steps of the headless run.

In a Win64 Shipping test package, all six D3D12 runs with the current model finished the stair turn, stayed upright for four seconds after stopping and exited normally. They covered column 1 at 50, 60 and 100 fps and column 2 at 100 fps. The three column 1 runs at 100 fps produced identical 405-step traces, with a 38.2° turn and 18.0° peak tilt during the stop. Shipping and Development trajectories differed. The previous model also stayed upright in its single Shipping run on column 2.

These are fixed simulation rates. Variable frame rate tests covered standing only. Both robots can fall on difficult terrain.

The [Windows host settings](../engine/Config/Windows/WindowsEngine.ini) skip global shader precaching at startup to avoid long waits for compute pipelines at shutdown. They also disable saving the user pipeline cache because Shipping crashed while writing its journal. Component precaching stays enabled. Some pipelines may take longer to create on first use or on subsequent launches. Projects that use only the plugin keep their own settings.

The [training bundles](../checkpoints/README.md) document earlier experiments. The Go2 policy there has different weights.
