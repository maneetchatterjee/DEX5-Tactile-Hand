# MAM-Hand — Maneet Anthropomorphic Manipulator

**Finger-motion videos, simulated tactile sensing, residual PPO, and recorded results.**

MAM-Hand is the public simulation and media showcase for the earlier five-finger prototype. The newer **MAM-25** CAD revision remains private and is not represented by these benchmark results. The former working name was DEX5; archived recordings may retain that label. This project is not affiliated with Unitree.

[![Public artifact checks](https://github.com/maneetchatterjee/MAM-Hand/actions/workflows/verify.yml/badge.svg)](https://github.com/maneetchatterjee/MAM-Hand/actions/workflows/verify.yml)

**Design files are withheld at the owner's request.** This repository does not distribute native CAD, STEP files, meshes, robot geometry descriptions, or CAD-generation scripts. The complete design and runnable model remain in the owner's local workspace.

[![Upright hand movements](docs/media/upright_open_close.gif)](https://github.com/user-attachments/assets/06ec6c30-eb50-4b01-9c56-c1ed3de9c259)

## Upright finger movements

Fingers point upward, with the palm facing the camera. The combined video includes opening and closing, individual curls, sequential closing, thumb opposition, and an index-thumb pinch posture.

https://github.com/user-attachments/assets/06ec6c30-eb50-4b01-9c56-c1ed3de9c259

[Front and three-quarter views](https://github.com/user-attachments/assets/6d02755f-0f48-4cb2-aba1-6a7797366bf7)

<details>
<summary><b>Play the individual movements</b></summary>

**Open and close**

https://github.com/user-attachments/assets/6cbe4bd9-c5dd-44ab-ae68-987b27f88e2c

**Individual finger curls**

https://github.com/user-attachments/assets/2cb53c02-7061-4fc6-b001-f52c725762c6

**Sequential closing and reopening**

https://github.com/user-attachments/assets/3a53308b-9db9-47f2-9ea0-87c7d8672580

**Thumb opposition**

https://github.com/user-attachments/assets/ee50ae6d-7907-4239-8abe-55152a933527

**Pinch posture**

https://github.com/user-attachments/assets/651a9cc1-9cae-4466-9d6a-bd3bf520c3ae

</details>

These upright clips are prescribed joint-motion animations. They contain no grasped object or physical tactile experiment.

## Learned grasp and lift

The recorded residual PPO policy closes around a free sphere and lifts it from a table. The object has no attachment constraint. Contact-pad colours show simulated normal force in the sensing regions.

https://github.com/user-attachments/assets/df4268f4-4259-445c-b864-69055338ad2b

<details>
<summary><b>Reference and tactile-masked controllers</b></summary>

**Reference controller**

https://github.com/user-attachments/assets/626b47e0-da42-4224-a19e-7d2f16002027

**PPO with tactile observations masked**

https://github.com/user-attachments/assets/f4861366-3be3-4099-9433-dd36ad052504

</details>

## Tactile observations and control

The simulated sensing layout has 105 normal-force channels: 15 palm channels, 45 across the phalanges, and 45 at the fingertips. The policy sees joint positions, velocities, tactile values, its previous actions, and episode phase. It does not receive object position or mass as observations.

Seven residual actions adjust five digit-closing commands and two wrist commands around a reference controller. A separate lift stage follows a prescribed trajectory. The public control code uses private model assets, which are not supplied here.

![Recorded synthetic tactile history](robotics/results/ppo_tactile_history.png)

## Recorded simulation results

The final benchmark used one sphere shape, modest mass/placement/friction variation, and 40 evaluation seeds. A successful five-second trial ended with more than 25 mm lift, no table contact, at least two contacting digits, and at least 0.8 seconds of continuous hold.

| Controller | Held lifts | Mean final lift (mm) |
|---|---:|---:|
| Reference | 40/40 | 46.4 |
| PPO + tactile | 40/40 | 46.0 |
| PPO, tactile masked | 40/40 | 45.6 |
| Random | 0/40 | -77.0 |

![Controller comparison](robotics/results/controller_comparison.png)

The reference and tactile-masked policies also achieved 40/40. **This benchmark does not establish a tactile-sensing advantage.** There is one training seed per learned condition and one object shape. These are simulation results; hardware, physical tactile calibration, and tendon transmission remain unvalidated.

Each released policy received 141,312 training steps across two model stages. Solver settings were refined after training. The recorded benchmark applies to the owner's complete private model, rather than arbitrary replacement geometry.

![Recorded training returns](robotics/results/training_returns.png)

## Public control code

- `robotics/mam_env.py`: Gymnasium observations, residual commands, reward and evaluation logic.
- `robotics/kinematics.py`: bounded fingertip inverse kinematics using a supplied MuJoCo model.
- `robotics/launch.py`: viewer and controller entry point.
- `robotics/scripts/run_experiment.py`: PPO training and evaluation.
- `robotics/results/ppo_tactile.zip` and `ppo_no_tactile.zip`: trained policy weights; these are model checkpoints, not CAD archives.

Execution requires authorised private MJCF scenes, configuration and geometry. Those assets are deliberately excluded. The public repository therefore provides a control-code reference and media showcase, rather than a standalone runnable hand model.

## Videos and data

MP4 files and poster images are under `robotics/results/`. The [motion gallery](robotics/results/upright_finger_movements/WATCH_VIDEOS.html) can be opened after cloning. Aggregate results and training histories are included. Exact joint trajectories, construction metadata and inverse-kinematics target data are excluded.

[Download the media-only release](https://github.com/maneetchatterjee/MAM-Hand/releases/latest)

## Repository checks

The public workflow checks that geometry files and CAD-generating source are absent, that media links resolve to included files, and that the public Python sources parse. Running or validating the complete simulation requires the private assets. Earlier full-model checks are historical evidence for the recorded experiments, not tests of this geometry-free distribution.
