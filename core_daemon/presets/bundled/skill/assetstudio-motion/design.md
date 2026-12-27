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
- Between two stands a foot finds its own way: the lift grows with the distance, from 4 to 20 cm. `air` entries replace that way by the places they name.
- When a leg is too short for its stand, the heel comes up as far as it has to, up to 70 degrees. Beyond that the foot does not get there, and the missing centimetres are reported.
- A body that hardly moves falls over when its weight lies outside of its feet. That is measured and reported; what else holds it, such as a wall or a seat, nobody but you knows.
- Bones do not stretch and nothing keeps one part of the body from going through another. What goes through is reported.

## Arms, hands and head

- A key of a hand lies in the space named in `in` and moves along with it until the next key: in `chest` or `path` it goes with the body, in `world` it stays where it is, in the other hand it follows that hand.
- Two keys far apart around the shoulder are joined by an arc around it, not by a straight line. With `linear` the way is straight.
- `thumb` and `fingers` turn the hand. The wrist bends about 65 degrees against the forearm, and how the forearm lies depends on the place of the hand and on `elbow`. What is missing is reported.
- `gaze` turns neck and head only. Keys of `head` are added to it.
- `chest` and `head` count from the direction of the path, so a turn of the hips below does not take them along once they have keys.

## Recorded clips

- A part without keys does what the clip does. A hand or foot with keys leaves the clip for the whole motion, also before its first and after its last key, except where a `free` key gives it back. Keys of hips, chest and head are added to the clip.
- `footDown` has the seconds in which the feet of the clip stand, in the seconds of the clip: `from`, `at` and `speed` say when that is in the design.
- `blend` mixes both clips joint by joint while it lasts. A foot that stands in one of them and not in the other slides meanwhile.
- A clip that is longer than a motion can be gives only the part between `from` and `to`.

`lines` are drawn into the pictures, so that it is seen whether a hand or foot meets a held thing or an edge.

## Loops

In a loop the curve runs from the last key on into the first one, so the first pose is passed like any other. Where the body travels, one turn covers what the path covers from its first key to its last; a foot that stands past the end is where the next turn has it.

## Changes and looks

- With a current design, `change` says what is to be different. Everything that comes back with the same values stays as it is, frame for frame. A moment that moves in time does so only for the parts whose keys move.
- `measuredProblems` were measured on the current state. A place that is not reached, a direction the wrist cannot give, a foot that slides and an end of a loop that does not meet its beginning are things the design asks for and does not get. Everything else in the list says what the body does; it may be meant that way.
