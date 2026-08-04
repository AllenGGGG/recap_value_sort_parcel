"""Generated FluxVLA Advantage prompt settings.

Copy these values into the corresponding train/inference dataset configs.
The numeric parquet labels are converted by EpisodeMetadataPrompter to
``Advantage: true.`` and ``Advantage: false.``.
"""

RECAP_DATA_ROOT = '/home/fiveages/data/recap_data'
FAIL_DATA_ROOT = '/home/fiveages/data/fail_data'

# Repeating the small failure dataset raises false-prompt exposure without
# cutting action windows out of their full episodes.
RECAP_TRAIN_DATA_ROOTS = [RECAP_DATA_ROOT] + [FAIL_DATA_ROOT] * 20

RECAP_TRAIN_PROMPTER = dict(
    type='EpisodeMetadataPrompter',
    training=True,
    block_dropout_prob=0.15,
    field_dropout_prob=0.05,
    control_mode='joint',
    use_speed=True,
    use_advantage=True,
)

RECAP_INFERENCE_PROMPTER = dict(
    type='EpisodeMetadataPrompter',
    training=False,
    control_mode='joint',
    desired_speed=1.0,
    desired_advantage=True,
    use_speed=True,
    use_advantage=True,
)

# Training dataset also needs: use_advantage=True
# Put the selected prompter immediately before PreparePromptWithState.
