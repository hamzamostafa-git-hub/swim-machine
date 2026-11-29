# Freestyle technique models (DRAFT)

These files describe what sprint and distance freestyle should look like, so the
app can later compare a swimmer against them. **Nothing here is used by the code
yet.** The models stay drafts until the coach approves every number.

- `freestyle_sprint.yaml`: sprint model
- `freestyle_distance.yaml`: distance model
- `common_mistakes.yaml`: mistakes that apply to both

Each value carries a status:

- **coach**: the coach's own description or number. Approved.
- **PROPOSED**: a number Claude suggested so the rule can be measured. Not approved.
- **open**: a question with no answer yet.

## The models in plain words (coach's description)

| | Sprint | Distance |
|---|---|---|
| Hand entry | In front of the shoulder | In front of the shoulder |
| After entry | Pull starts immediately | Glide first, stretching the arm as far as possible |
| Elbow in the pull | Straight, may be very slightly bent | Bent |
| Finish | Hand beside the body, elbow straight, arm parallel to the body | Same |
| Hand | Open, fingers together | Same |
| Recovery | Straight or slightly bent arm | High elbow, hand close to the body |
| Body rotation | Less (high stroke rate, little glide) | More (to stretch in the glide) |
| Kick | As much as you can | 4 kicks per arm cycle (for now) |
| Stroke rate | Not decided | Not decided |

**Common mistakes (both styles):** one arm starts pulling before the other has
finished or while it is in recovery (no balance); wrong head position or too
much head movement; kicking less while breathing; crossover (the pulling arm
crosses the body's centre line).

## Proposed numbers (waiting for approval)

| Rule | Sprint | Distance |
|---|---|---|
| Entry: wrist sideways from shoulder | at most 0.10 m | at most 0.10 m |
| Glide time before the pull | under 0.1 s | 0.2 to 0.6 s, elbow at least 160° |
| Elbow angle in the pull (180° = straight) | 160° to 180° | 90° to 130° at mid-pull |
| Finish: elbow | at least 160° | at least 160° |
| Finish: upper arm from body (0° = along the body) | at most 20° | at most 20° |
| Finish: wrist to hip | at most 0.15 m | at most 0.15 m |
| Recovery elbow angle | 150° to 180° | 60° to 110°, elbow above wrist |
| Peak shoulder rotation from flat | 30° to 45° | 40° to 60° |
| Head movement (outside breaths) | at most 0.05 m | at most 0.05 m |
| Breath detected when head turns | over 45° | over 45° |
| Kick drop while breathing | at most 25% fewer kicks | at most 25% fewer kicks |
| Crossover | wrist must not pass the centre line (0.03 m allowed for tracking noise) | same |

## Not measurable yet

- **Hand open, fingers together:** the body tracker sees only three points on
  each hand. This needs a separate hand tracker and a clear view of the hand.
- **Kicks:** the legs must be in the frame.
- **Rotation on a bench:** lying on a bench limits how far the body can turn,
  so dry-land rotation numbers may differ from the pool.
