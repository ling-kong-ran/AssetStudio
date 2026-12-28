# Internal reference workflow

## split
The user request and the assigned references determine the design. Each prototype identifies one local geometry and its four-view drawing. Placements share that geometry and give the scale, position, orientation and joint relationships of each instance. Orders and names have no geometric meaning. The declared dependencies identify which approved components a worker needs before it can start. Each worker receives the shared design and its own assignment in a fresh context.

The camera comparison uses the designated concept. All image boxes are fractions of the original frame. An imageBox belongs to a placement, and a cropBox identifies detail for a drawing. When available, measurement specifies the region used for automatic foreground separation of the whole model. It does not crop the frame, alter the concept or remove any projected model geometry. An existing foreground mask takes precedence.

The assembly checks members' extents, relative positions, declared contacts, permissible intersections, joint axes and range of motion. The image projection checks the visible outline and enclosed background regions. A difference in that projection can come from foreground separation, a camera ambiguity, or geometry. A change to measurement alone preserves the geometry and checked drawings.

## blueprint
One component is checked against the concept, assigned design and actual camera directions. The oblique panel, top, front and right each have their own projection and evidence. Local +Z is down on the top panel and left on the right. Supplementary cameras add visibility and are checked alongside these four. Opposite orthographic projections of an opaque solid have corresponding outer outlines and through-openings after the camera-axis reflection. Background segmentation and occlusion can make pixel evidence uncertain. An unseen detail remains unverified. Each reported discrepancy goes to the next drawing task of this component.
