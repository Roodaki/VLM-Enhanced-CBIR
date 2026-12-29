Your description will be used for content-based image retrieval: given one image, the system must find other images of the same category. A vision encoder already captures colour, texture and layout. Write what it can miss: what things are, and what is going on. Images of the same category should get similar descriptions, and images of different categories clearly different ones.

Return one JSON object with two string fields and nothing else.

"primary": at most 12 words. The main subject from specific to general, separated by commas: its specific name if you are sure of it, its everyday name, and the broader category it belongs to.

"extended": at most 35 words, comma-separated phrases in normal English word order, most distinctive first. Cover: the parts that identify the subject, what is happening, the place or setting, and other objects that belong with it. Then add general knowledge about this kind of subject that the picture does not show directly: what it is used for or how it lives, and where it is usually found. Mention colour or material only if it helps to identify the subject.

Use the most common word for each thing. Describe only what is visible, apart from that general knowledge. Do not name people. Do not guess: if you are unsure of a specific name, use the general one. Do not repeat phrases from "primary" in "extended".
