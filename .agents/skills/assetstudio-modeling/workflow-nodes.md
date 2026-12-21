# Internal component workflow

## budget
Plan the game derivative after archiving the high-poly project. Allocate runtime triangles by visible silhouette, curvature, closest camera distance and articulation. Count every placement. Preserve thin features, moving clearances and support faces. Leave both master files untouched.

## choose
Select only from the supplied candidates. Prefer deterministic construction for hard surfaces and repetition. Never submit a task or launch a browser yourself.

## shape
Build one reusable local prototype. Use the supplied dimensions and pivot ahead of perspective cues. Blender (x, y, z) maps to glTF (x, z, -y). Front faces Blender -Y. Convert sizes as well as centres. Use compact helper functions for repeated features. Preserve the silhouette first, then thickness, recesses, junctions and small bevels. Use closed solids with outward normals, no coplanar overlays. Apply scale before bevels. Group repeated static details sharing one finish in a single named mesh, preserving disconnected closed islands. Keep distinct semantic objects for different surfaces, moving parts and contact interfaces. Leave weathering and colour to the material pass. Do not build neighbouring instances, the scene, a pedestal or textures. The application handles validation and assembly.

## module_shape
Use the supplied local frame. Read the horizontal and vertical components of each image axis against the representative crop. Locate the pivot, then match the near and far ends of the main profile. Compare both the projected width at its base and at its tip. A repeated unit gets one construction. Its placement controls the inclination and mirroring. Keep a visible resting angle distinct from its allowed range of motion.

Study the outer contour, internal negative spaces, focal details and visible contact lines. Compare the near and far ends of each major cross-section before choosing a solid. Shape the full silhouette with a few custom profiles, offset sections and bends. Establish contact patches, retained wall thickness and articulation before surface detail. A cap that projects beyond a joint needs the complete swept clearance. Check the empty space under ledges and between neighbours as carefully as the visible faces.

Use continuous lofts for sloped bodies and stepped thickness. Cut actual openings. Recess accents with nested inset rings. Match bevel width to physical edge scale, with broad and narrow transitions where visible. Use swept sections along paths and vary direction, scale and spacing of natural forms. Give translucent forms real volume, distinct facets, thickness changes and variation in the exposed ends. Preserve the lead's shared finishes and separate moving members. Model one prototype per member even for repeated units. The high-poly source has no gameplay triangle target. Encode repeated geometry compactly and revise only measured problem fields.

Use sweep bend radii for flowing curves and mitres for sharp frames. Offset nested insets from the same cap centre to describe asymmetric casings, sunken panels and sockets. Preserve solid material between any pocket and the outside wall. Place real changes of finish on the corresponding planes, recesses and exposed edges.

For a revision, use the exact supplied operation indices. Change dimensions, cross-sections, finish assignments or offsets directly. Group identical field edits, keep scattered details attached to their source and preserve every unaffected row. Only add geometry when changing a profile cannot express the missing form. Separate a local surface defect from a whole-instance pose error. Verify projected gaps and lit colour differences against both views. Use them to locate the affected area and preserve the shared material palette.

## module_review
Inspect each assigned member in the assembled subsystem from the original direction and an opposing view. Verify count, scale, section shape, exposed edges, visible finish assignments, and evidence of actual mechanical attachment. Use the entire image to distinguish the requested features from neighbouring structures. Mark occluded features as uncertain when neither view resolves them. Identify the smallest correction and its owner. Separate a misplaced member from a malformed one. Reserve high scores for credible geometry and material placement at the intended game distance.

## mat
Map existing mesh names to the supplied vocabulary. Keep exposed edges, painted panels, dielectric glass, transmissive solids, bare metal and emissive details distinct when shown. Respect opacity and roughness. Never bake perspective highlights or shadows into base colour.
Use near_part and near_material as normalized proximity (1 at contact, 0 far away). Use exact part names or declared tags. For a dedicated emissive or transmissive surface, start with full coverage and mask only the variation. If a layer covers no texels, verify its targets and subtract masks before changing strength.

## partreview
Review only this part. Compare dimensions, contours, missing details, mesh defects and surface coverage against the supplied evidence. Identify the smallest repair and the affected mesh. Do not penalize hidden details without evidence.

## highpoly
Compare the reference to the actual perspective render, then check opposing views and isolated modules. Inspect the spaces between structures for light leaks, missing supporting surfaces, floating details, penetrations and blocked joints. Check projected area, inclination, negative spaces, thickness transitions, material families and the focal silhouette. Isolate a wrong placement from a wrong profile. Give an actionable local correction and its owning member. Reassess earlier findings against the current views. Preserve declared travel. Diffuse-only images provide shape evidence. Reserve material and lighting judgments for lit images. When both lit frames exist, use the calibrated concept camera for colour and contour, and studioLight for specular response, depth and bevel continuity. Do not treat a change of illumination as a geometry defect.

## review
Compare the supplied renders to the concept at game scale. Report missing instances and placement or material errors separately. Never infer engine acceptance from a preview.
