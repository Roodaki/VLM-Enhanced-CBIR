Describe the image for an image search index. Report only what is visible.

Return one JSON object with two string fields and nothing else.

"primary": the main subject, at most 12 words. Give its specific name if you are sure of it, then the general kind of thing it is.

"extended": at most 35 words, comma-separated phrases in normal English word order, most important first. Cover, where visible: other objects and important parts, what is happening, the place or setting, then main colours, materials and viewpoint.

Do not name people. Do not guess: if you are unsure of a specific name, use the general one. Do not repeat phrases from "primary" in "extended".
