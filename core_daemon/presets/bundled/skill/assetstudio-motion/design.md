# How a motion is written down

What the motion is, its timing, every pose and how much of it is recorded is yours to decide. This page only says what the parts of the format do where their names do not tell it. Nothing here is a wish about the design.

## The request and its pictures

- What the request fixes stays as it is given: numbers, sides, orders, directions, and what it excludes. Left and right are those of the body, not of the viewer.
- A picture marked as a reference shows what is wanted. Moments of a video carry the second they were taken at.

## Time

- There are 30 frames in a second. Every part has keys of its own at times of its own: parts that have keys at the same second start and turn round together, parts with other seconds do not.
- A curve that goes on in the same direction passes a `smooth` key without slowing down, and rests where the direction turns. `stop` rests in the key. `hit` is fastest just before the key and stands still in it. `linear` keeps its speed, which changes at once in the key.
- Between two keys with the same values a part stands perfectly still.
- `beats` change nothing in the motion. They say which seconds are drawn and what each picture has to show.

## The body and the ground

- The solver works from the hips outward: path, hips, trunk, head, legs, then arms. Moving the hips takes everything along except feet that stand and hands whose keys lie in `world`.
- A foot with a `stand` stays where it is until the stand ends, however the body moves. A foot without keys keeps to the clip or to its place under the body, and slides over the ground when the path moves; that is reported.
- Between two stands a foot finds its own way: the lift grows with the distance, from 4 to 20 cm. `air` entries replace that way by the places they name. There is no extra lift between two places in the air.
- During `jumps` the hip height follows a parabola between its actual heights at takeoff and landing, including the clip. The height of any hip key inside this interval is ignored. Feet left to the clip move with the change of height during the flight.
- When a leg is too short for its stand, the heel comes up as far as it has to, up to 70 degrees. Beyond that the foot does not get there, and the missing centimetres are reported.
- `knee` turns the direction of the bend outward from the toes. The solver carries this direction from the vertical leg to its hip-to-ankle axis. A turn of the body above a planted foot does not reverse that direction.
- A body that hardly moves falls over when its weight lies outside of its feet. That is measured and reported; what else holds it, such as a wall or a seat, nobody but you knows.
- Bones do not stretch and nothing keeps one part of the body from going through another. What goes through is reported.

## Arms, hands and head

- A key of a hand lies in the space named in `in` and moves along with it until the next key: in `chest` or `path` it goes with the body, in `world` it stays where it is, in the other hand it follows that hand.
- Two keys far apart around the shoulder are joined by an arc around it, not by a straight line. With `linear` the way is straight.
- `thumb` and `fingers` turn the hand. When both are present at each end of an interval, they rotate together with the key easing. The rotation follows the shorter arc at the interval midpoint. Intermediate keys identify the direction and number of turns. The wrist bends about 65 degrees against the forearm, and how the forearm lies depends on the place of the hand and on `elbow`. What is missing is reported.
- `gaze` turns neck and head only. Keys of `head` are added to it.
- `chest` and `head` count from the direction of the path, so a turn of the hips below does not take them along once they have keys.

## Saved clips

- A part without keys does what the clip does. A hand or foot with keys leaves the clip for the whole motion, also before its first and after its last key, except where a `free` key gives it back. Keys of hips, chest and head are added to the clip.
- `footDown` has the seconds in which the feet of the clip stand, in the seconds of the clip: `from`, `at` and `speed` say when that is in the design.
- `blend` mixes joint rotations, hip height and horizontal velocity. Position continues from the previous clip's path. With no blend, the incoming pose is used at `at`.
- Repeating a clip carries its horizontal displacement into the next cycle. `travel` adds the motion inferred from its steps.
- A clip that is longer than a motion can be gives only the part between `from` and `to`.

`lines` are drawn into the pictures, so that it is seen whether a hand or foot meets a held thing or an edge.

## Loops

In a loop the curve runs from the last key on into the first one, so the first pose is passed like any other. Where the body travels, one turn covers what the path covers from its first key to its last; a foot that stands past the end is where the next turn has it.

## Changes and looks

- With a current design, `change` says what is to be different. When the answer format offers `changes`, each supplied track replaces that list and omitted fields keep their keys. Interpolation, shared reference frames and the whole-body solve can affect neighbouring times and linked joints.
- When the answer format offers `script`, it computes the same data in Blender. A complete design uses the variable `design`. An interval uses `keys` and has the same ownership and timing constraints as a direct answer. Only the expanded data is saved in the motion.
- When the answer format offers `sections`, the main design supplies the shared clock, path, contacts, clip timing and keys at joins. Each independent section receives the boundary positions and velocities of that shared design, and new keys only from sections it lists in `needs`. Each works in absolute seconds inside its own interval. With `retouch`, the named sections and those depending on them run again. With `changes` on a sectioned motion, only specified shared fields are replaced. Lists omit section keys identified by `sectionTimes`. Both operations can be combined. All retained and revised keys are solved as one motion.
- TARGET pictures show the actual mesh on the chosen rig, after retargeting, local edits and manual keys. The two views share the same frame and fixed ground grid. The cameras follow the hips horizontally. Frame numbers start at zero. Surface counts refer to pairs of triangles crossing between mapped body regions; they are not distances. Contact travel tracks a corresponding surface vertex across each adjacent pair of frames and restores removed path travel for an in-place clip.
- At a join, velocity change is the length of the difference of the two velocity vectors. For a loop, horizontal travel and the heading change specified by `path` are accounted for before comparing the ends. Measurements describe the result; timing, impact, pose and the intended kind of contact come from the request and the design.
- `measuredProblems` were measured on the current state. A place that is not reached, a direction the wrist cannot give, a foot that slides and an end of a loop that does not meet its beginning are things the design asks for and does not get. Everything else in the list says what the body does; it may be meant that way.
