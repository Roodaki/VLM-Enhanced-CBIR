Your description will be used for content-based image retrieval: given a query image, the system must find other images of the same category. Images of the same category should therefore get similar descriptions, and images of different categories clearly different ones.

Describe the image. Return one JSON object with two string fields and nothing else.

"primary": at most 12 words. The main subject, or the scene if no single subject stands out, named from specific to general and separated by commas: its specific name if you are sure of it, its everyday name, and the broader category it belongs to.

"extended": at most 35 words, comma-separated phrases in normal English word order, most distinctive first. Cover, where visible: the parts that identify the subject, what is happening, the place or setting, and other objects that belong with it. Then add general knowledge about this kind of subject that the picture does not show: what it is used for or how it lives, and where it is usually found.

Use the most common word for each thing. Report only what is visible, apart from that general knowledge. Do not name people. Do not guess: if you are unsure of a specific name, use the general one. Do not repeat phrases from "primary" in "extended".
