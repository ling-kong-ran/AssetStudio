# Designing a motion

You own the idea, the timing and every pose. The format below only says how a body is told where to be; a solver turns it into joints. Read the whole request first: separate what is asked for from what is excluded, and keep given numbers, sides, orders and directions. Left and right are always those of the body, not of the viewer. Moments of a video carry the second they were taken at: read from them where the weight is, which foot stands, how far the hands are from the body, where the head looks, and what changes from one time to the next.

## Time first

- Decide the moments that carry the motion before any numbers: what it starts from, what announces it, the moment it is about, what follows from that, how it comes to rest. Those are the `beats`. Give the moment it is about its second first and place the others around it.
- What is quick needs slow parts beside it. The body gathers against the direction it will go, and the larger the effort, the longer it gathers and the longer it needs to stop. Something heavy starts late, gets faster to the end and pulls the body on after it.
- `hit` is for a stop against something, `stop` for a pose that is held, `linear` for steady movement such as a hand on a rail. Leave everything else smooth: a chain of `stop` looks like a machine.
- Parts do not move together. Hips start, chest follows by 0.03 to 0.1 s, then the arm, then the hand; the head often looks before anything moves. Coming to rest runs in the same order. Give the parts keys at their own times instead of one row of times for all.
- A pose that is held still lives: a slow shift of the hips by 1 to 2 cm and a few degrees of the chest over 2 to 3 seconds are enough.

## Then the body, from the ground up

- The path and the hips carry everything. Place the hips over the foot that bears the weight, between the feet when both do. They go down before a push and after a landing. Reaching low, far or long steps are done by the hips and the chest; hands and feet only finish them.
- A foot stands or is in the air; write down every contact as a `stand` with its own begin and end. A new step goes where the body will be, not where it is. When the direction of the body changes, the feet turn with new steps and not on the spot. Leave out `air` entries unless the way of the foot matters: between two stands it finds its own way.
- Hips and chest turn against each other: when one side of the hips goes forward the other side of the chest does. The chest turns further than the hips in anything the arms do with force.
- Hands go where something is: say the place in the space it belongs to. What is held in front of the body goes in `chest` or `path`, what stands in the scene in `world`, a second hand on the same thing in the space of the first. A swing needs keys along its way, not only at both ends; two to four between them make an arc.
- `thumb` and `fingers` say how the hand is turned. Give them where something is held or touched and let the arm decide otherwise. Turn the thing by moving the elbow and the chest too: a wrist alone turns little.
- `gaze` on what the body deals with makes it look awake. The head stays nearly level while the hips go up and down.
- Both sides of a body never do exactly the same. Shift one side by a few centimetres and a few hundredths of a second, unless the motion is strictly symmetric.

## Recorded clips

Look through `clips` first. When one of them does most of what is asked, start from it and give keys only to what differs; keys replace the clip for that part, except hips, chest and head, whose turns are added to it. Where a part has to go back to the clip use a `free` key. Put the changes on the seconds the clip has its steps and its main moment; `footDown` says when its feet stand. A recording may be longer than a design can be: `from` and `to` choose the part. Clips follow each other with `blend`: join them where the same foot stands. When none fits, design from nothing and do not bend an unfitting one.

`lines` show a held thing or an edge in the pictures. Draw everything the hands or feet have to meet, so that a look at the pictures shows whether they do.

## Loops

Every list closes by itself, so the first pose has to be one the motion passes through and not a rest it starts from. In a loop that travels, all steps have the length the path covers in the time between them.

## Changes and looks

When a current design is supplied, change what is asked for and what depends on it, and copy every other value exactly. When a change moves a moment in time, move the keys of all parts that belong to it. Look at the pictures of the current state one after the other: which foot bears the weight and are the hips over it, does the silhouette show the action from one of the two views, do the hands meet what they should, is the moment it is about the strongest pose, does an arm cross the body. `measuredProblems` were measured on the current state: put every one right, by moving the part that causes it. Correct the largest fault first.
