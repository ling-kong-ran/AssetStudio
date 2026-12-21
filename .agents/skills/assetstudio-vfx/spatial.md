# Spatial layer and material contract

Use every listed root field. Each entry in layers follows layerFields exactly. Supply values explicitly even when zero. The capabilities describe legal operators and bounds, never a composition to copy.

## Coordinate system and timing

- Each row has a name, mode, rig, bind, count, start, end, color, heading, spread, reach, height, width, bend, stagger, x, z, opacity, controls. Reference slots by form followed by their zero-based index. Give unrelated layers different sources and time windows when appropriate.
- Positions, height, width and reach are in effect radii. Planar heading is in degrees around +Y with direction (cos heading, sin heading) in XZ. At the gameplay camera, screen right is (cos 0.46, −sin 0.46) and downscreen is (sin 0.46, cos 0.46) in XZ. Apply directions to the appropriate layer. Spread is angular width in degrees. Bend is signed. Stagger distributes release within a layer.
- Layer lifetime is [start, end) with at least two frames. Each end must be at most frames. Looping layers use the complete clip. Use per-layer timing for local actions. Align the actual physical contact to event. Use count 1..64, respect singleInstance, and opacity 0..1. Include a textured operator. Excluded particle modes are listed in particles.
- Rig must be one of the options listed for that operator, or null when there is no rig. Use controls as an array of objects with one control name each. Use an empty array for no local controls. Never emit controls at the root. Keep all coordinates and values within the supplied bounds.

## Geometry and motion operators

- print samples a ground field. fault extrudes a segmented surface around a path. Split and claw accept a front control for one-way propagation. Travel is a fraction of layer lifetime, heat is local glow duration and uplift scales displacement. With no front, the segment path expands in both directions. Each path owns its origin, orientation and activation interval.
- seal extrudes three registered relief regions with separate rim timing. Available controls are die, circuit and carving. Die controls thickness, compression, chase and contrast. Circuit takes one listed identifier. Carving accepts up to 12 relief regions with normalized centers and radii, signed depth, local activation and brightness.
- cut sweeps a curved strip. Edge is an optional hex color control. Coil winds a path. Wake tracks a surface. Draw contracts toward a source. Scatter emits streaks. Spark emits fragments. Stone and spall are ballistic solids. Crystal exposes solid facets. Bolt draws a channel. Light illuminates an area.
- Jet extrudes a column. Crest and wall raise surfaces. Surge deforms a connected liquid volume. Vapor advects smoke. Apparition integrates a textured volume along the line of sight. Its optional controls are flowPath for trajectory, follow for lag, profile for thickness, staging for light, rhythm for mass, wake for surface motion, molt for shedding, glaze for highlights and gesture for local articulation. Gesture includes a and b regions in normalized image space plus color and the listed values. Joints requires gesture and contains exactly two joint records. Coordinates on the material use top-left as origin.
- Bind is null unless the motion needs an explicit dependency. Otherwise supply source as a different slot ID and relation from relationToConsumersAndSources. Each entry declares the legal consumers and sources by mode. Use surface for emission at a moving surface, root for anchoring to a material feature, shed for fragment emission, trail for a swept edge, mist for a moving body, contact or splash for a surface response, and charge for inward motion. Contact and splash require follow on the source. A layer can be independent even if another visible layer overlaps it.

## Art requests

Supply materials as one object of four short image descriptions. Each is a distinct texture cell, not a screenshot. Direct shape, material, color, negative space and edge treatment. Ground is an overhead footprint, mantle is the dominant isolated shape, wake is sampled horizontally along motion, vapor is a soft field. For relief operators keep UV regions registered to geometry. A seal samples ground, mantle and wake for outside, center and inside. A trench samples mantle across a straight centerline. All four cells require visible material and black margins. Leave movement and perspective to the renderer.

When canReuseMaterials is true return null for materials to keep the existing atlas on a motion edit. Request new art only if the user asks for a material change and no layer is locked.
