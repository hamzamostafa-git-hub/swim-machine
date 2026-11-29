# Freestyle technique models (DRAFT)

These files describe what sprint and distance freestyle should look like, so the
app can later compare a swimmer against them. **Nothing here is used by the code
yet.** The models stay drafts until the coach approves every number.

- `freestyle_sprint.yaml`: sprint model
- `freestyle_distance.yaml`: distance model
- `common_mistakes.yaml`: mistakes that apply to both

Each value carries a status:

- **coach**: the coach's own description or number. Approved (some may still change).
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
| Recovery | Straight or slightly bent arm | High elbow pointing to the sky, elbow above the hand |
| Body rotation | Less (high stroke rate, little glide) | More (to stretch in the glide) |
| Kick | As much as you can | 4 kicks per arm cycle (for now) |
| Stroke rate | Not decided | Not decided |
| Head | In line with the body, face down, eyes to the floor | Same |

**Common mistakes (both styles):** one arm starts pulling before the other has
finished or while it is in recovery (no balance); wrong head position or too
much head movement; kicking less while breathing; crossover (the pulling arm
crosses the body's centre line).

## Approved numbers (coach, 2026-11-29)

| Rule | Sprint | Distance |
|---|---|---|
| Elbow angle at mid-pull (180° = straight) | | 110° to 140° |
| Finish: gap between the hand and the thigh | at most 5 cm | at most 5 cm |
| Recovery | | elbow above the hand, pointing to the sky |
| Entry: wrist sideways from shoulder | at most 10 cm (may change) | at most 10 cm (may change) |
| Crossover | wrist must not pass the centre line (3 cm allowed for tracking noise) | same |
| Phases | entry, pull, finish, recovery (for now) | entry, glide, pull, finish, recovery (for now) |

**Correct head position:** in line with the body, face down, eyes on the pool
floor, neck neutral. No angle tolerance given yet.

**Arm timing** (one arm pulling before the other has finished) is a *soft
warning*, not a hard rule. It's the coaching cue against arm dropping.

## Still PROPOSED (not approved, kept for now)

| Rule | Sprint | Distance |
|---|---|---|
| Elbow angle in the pull | 160° to 180° | |
| Glide time before the pull (coach unsure) | under 0.1 s | 0.2 to 0.6 s, elbow at least 160° |
| Finish: elbow | at least 160° | at least 160° |
| Finish: upper arm from body (0° = along the body) | at most 20° | at most 20° |
| Recovery elbow angle | 150° to 180° | 60° to 110° |
| Peak shoulder rotation from flat (coach unsure) | 30° to 45° | 40° to 60° |
| Head movement (outside breaths) | at most 5 cm | at most 5 cm |
| Breath detected when head turns | over 45° | over 45° |
| Kick drop while breathing | at most 25% fewer kicks | at most 25% fewer kicks |
| Arm timing detection | pull starts while the other arm is still in pull or recovery | same |

## Still open

- Sprint kick count (no number yet), stroke rate, most important mistake.
- Head tilt tolerance.
- Whether the legs are free to kick on the bench; if not, filming underwater instead.

## Not measurable yet

- **Hand-to-thigh gap at the finish:** from the side this gap is depth, which
  the tracker can only guess. It needs a front view or an underwater view from below.

- **Hand open, fingers together:** the body tracker sees only three points on
  each hand. This needs a separate hand tracker and a clear view of the hand.
- **Kicks:** the legs must be in the frame.
- **Rotation on a bench:** lying on a bench limits how far the body can turn,
  so dry-land rotation numbers may differ from the pool.
