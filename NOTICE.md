# Notices

BallBallYou code is copyright (c) 2026 BallBallYou and is released under the
[MIT License](LICENSE).

## dPickleBall

This project was built for dPickleBall and contains code adapted from the
upstream project:

- [dPickleBall environment](https://github.com/dPickleball/dPickleBallEnv)
- [dPickleBall project site](https://dpickleball.github.io/)
- [Customized ML-Agents fork](https://github.com/dPickleball/dpickleball-ml-agents)

The adapted dPickleBall portions remain under the upstream MIT License and
carry its notice: copyright (c) 2025 dPickleball. Unity executables, the
official competition driver, and datasets come from their respective upstream
sources. The ML-Agents integration used commit
`633eaf744efbb4b95de03b75315c39ba796e1a7d`.

## Model checkpoints

The competition checkpoint was produced by BallBallYou and is distributed
separately from this source repository. The competition scripts expect the
verified checkpoint beside them as `submission/BallBallYou_Weight.pt`. The
checkpoint is not part of the dPickleBall, CleanRL, or AIcrowd distributions.

## CleanRL and AIcrowd

The PPO implementation and IMPALA-style convolutional blocks in
`Final_Project/train_ppo.py` and `Final_Project/model.py` draw from
[CleanRL's Procgen PPO implementation](https://github.com/vwxyzjn/cleanrl).
CleanRL is copyright (c) 2019 CleanRL developers and is distributed under the
MIT License.

CleanRL's IMPALA-CNN implementation was adapted from the
[AIcrowd NeurIPS 2020 Procgen starter kit](https://github.com/AIcrowd/neurips2020-procgen-starter-kit/tree/142d09586d2272a17f44481a115c4bd817cf6a94).
That portion remains under the Apache License 2.0. A copy is provided in
[`LICENSES/Apache-2.0.txt`](LICENSES/Apache-2.0.txt).

## MIT terms for upstream material

Copyright (c) 2025 dPickleball  
Copyright (c) 2019 CleanRL developers

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is furnished
to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.
