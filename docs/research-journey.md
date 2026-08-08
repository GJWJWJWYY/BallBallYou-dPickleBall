# Research journey

BallBallYou went through three main designs before the competition version was
finished.

## 1. DreamerV3-style world model

The first version used a PyTorch DreamerV3-style architecture with a
categorical recurrent state-space model, image encoder and decoder, two-hot
prediction heads, imagined actor-critic updates, rollout collection, and a
historical model pool.

Reconstruction loss fell during the 10,000-step run, and the imagined policy
continued to change, but the real Unity evaluation ended 0:50. The world model
was learning its training objective without producing a useful game policy.
That result led us back to direct, model-free control.

![DreamerV3-style world-model training](../assets/dreamer_worldmodel.png)

![DreamerV3-style policy training and real evaluation](../assets/dreamer_policy.png)

## 2. Transformer PPO

The next version used a four-channel semantic mask, a 60-frame Transformer,
factorized actions, behavior cloning, and separate score and shaping rewards.

Behavior-cloning pretraining ran successfully, but we replaced this version
before starting online PPO. The experiment confirmed that the two reward
streams were useful, while the four-channel input, long history, and temporal
model were more complex than the task required.

## 3. IMPALA-CNN, BC, and PPO

The final version simplified the observation and training pipeline:

- one signed semantic mask per frame and a 32-frame stack;
- mirrored images and actions so both sides use the same representation;
- an IMPALA-style CNN with three categorical action heads;
- separate critics, discounts, returns, and GAE calculations for score and
  shaping rewards;
- behavior cloning followed by PPO;
- self-play against current and historical policies; and
- child-process inference with a local fallback for competition.

Behavior-cloning checkpoints were selected by held-out action accuracy.

![Final behavior-cloning training](../assets/final_bc.png)

The PPO figure tracks entropy, approximate KL, policy loss, and both value
losses during opponent-pool training.

![Final PPO opponent-pool training](../assets/final_ppo_pool.png)

Point frequency changed during rollout collection. Rally length, service
resets, opponent selection, and policy behavior can all affect this number, so
we treated it as a training diagnostic rather than a score by itself.

![Points observed during self-play collection](../assets/selfplay_points_pace.png)

## What remained in the final version

The final agent kept the strongest ideas from the earlier work: semantic image
processing, a shared view for both sides, factorized actions, and separate
reward streams. It dropped the learned world model and Transformer to make
training and competition inference smaller and more direct.
