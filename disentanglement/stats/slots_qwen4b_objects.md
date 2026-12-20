# What the clutter slots respond to: qwen4b on objects

Partitioned autoencoders with the frozen settings, trained again on folds [0, 1] (full: every version; leave out: without text_traps and everything), read on the scenes each fold edits (RULES section 14). Slots are the 256 clutter slots. Base versions of the profile: random_objects, lookalikes, text_traps.

## Primary reading: the full autoencoder (RULES section 14, rule 4)

| folds | active slots | type-specific | mixed | shared | mass in specific % | mass in shared % | reading |
|---|---|---|---|---|---|---|---|
| pooled | 95 | 69 | 18 | 8 | 73.5 | 6.4 | catalogue |
| fold 0 | 98 | 68 | 22 | 8 | 72.7 | 7.3 | catalogue |
| fold 1 | 94 | 71 | 21 | 2 | 74.2 | 1.6 | catalogue |

**Stated reading (it must hold in every fold, otherwise mixed): catalogue.**

## Type-specific slots per version (full autoencoder, pooled)

| version | slots whose largest share is this version and is type-specific | mass of those slots % |
|---|---|---|
| random_objects | 25 | 28.5 |
| lookalikes | 29 | 27.2 |
| text_traps | 15 | 17.8 |

## Slots on clean and untouched squares (full autoencoder, pooled)

| squares | mean firing rate of the active slots % | active slots firing on at least 5% of these squares |
|---|---|---|
| clean picture, all squares | 0.2 | 0 |
| random_objects, untouched squares | 1.2 | 1 |
| lookalikes, untouched squares | 1.4 | 2 |
| text_traps, untouched squares | 1.0 | 1 |

## Leak removed by the edit of section 10 (share of 1 − cos with the clean twin removed, pooled)

| version | squares | full autoencoder % | leave out autoencoder % |
|---|---|---|---|
| random_objects | object | 26.8 | 29.3 |
| random_objects | background | 16.4 | 15.7 |
| random_objects | clutter | 31.4 | 31.3 |
| lookalikes | object | 30.2 | 31.9 |
| lookalikes | background | 14.9 | 14.0 |
| lookalikes | clutter | 30.5 | 30.8 |
| text_traps | object | 38.4 | 12.9 |
| text_traps | background | 20.6 | 1.4 |
| text_traps | clutter | 37.8 | 2.6 |
| everything | object | 49.0 | 35.9 |
| everything | background | 25.3 | 11.8 |
| everything | clutter | 32.9 | 22.9 |

## Secondary reading: the leave out autoencoder on the clutter squares of text_traps (RULES section 14, rule 6)

Leak removed on text_traps clutter squares: leave out 2.6%, full 37.8%; ratio 0.07. **At most 0.5: the unseen clutter is mostly not captured by the slots.**

- fold 0: leave out 2.5%, full 37.9%, ratio 0.07
- fold 1: leave out 2.7%, full 37.6%, ratio 0.07

## Mean total clutter-block activation per clutter square

| version | full autoencoder | leave out autoencoder |
|---|---|---|
| random_objects | 84.10 | 90.17 |
| lookalikes | 78.09 | 84.02 |
| text_traps | 69.73 | 9.04 |
| everything | 79.20 | 61.17 |

## The leave out autoencoder's own slot classes (pooled)

| active slots | type-specific | mixed | shared | mass in specific % | mass in shared % | reading |
|---|---|---|---|---|---|---|
| 128 | 85 | 40 | 3 | 65.7 | 1.5 | catalogue |

## Closest leave out direction to each full-autoencoder slot (cosine of the decoder columns, same fold)

| fold | text-specific full slots | median closest cosine | other active full slots | median closest cosine |
|---|---|---|---|---|
| 0 | 14 | 0.295 | 84 | 0.798 |
| 1 | 15 | 0.352 | 79 | 0.803 |

