AI Use Disclosure; some parts of this software were written with AI assistance, specifically Github Copilot.


----------------------------------------------------------------------------------------------------------------------------------
Prompt 01
----------------------------------------------------------------------------------------------------------------------------------
This is a Python PyQt6 application built around Docling, it's primary purpose is performing OCR on scanned documents (in either PDF or Image format), to then (if the user chooses to do so) translate the OCR output.

Currently save_triggered is what triggers the actual OCR process. I want the OCR process to start when the user pushes the ocr_start_button (which triggers the start_ocr_clicked method).

ocr_start_button
is grayed out/disabled on startup; when both an input file and ocr engine are selected the button should be enabled

start_ocr_clicked
will convert the ocr input to json (which supposedly is a lossless docling format suitable for further processing and conversion)

save_triggered 
will take the json formatted OCR output and convert it to the file format chosen in the save file dialog, supposedly conversion is entirely handled by docling, if no ocr processing has taken place yet, then show a message box informing the user about this

In case there are any questions in regards to architecture first consult with me.
----------------------------------------------------------------------------------------------------------------------------------
Prompt 02 - VLM Pipeline
----------------------------------------------------------------------------------------------------------------------------------
I want to have the option to choose a VLM based OCR engine as well (such as SmolDocling or GraniteDocling), what would be the best option for integrating that in the existing project? How do VLM models for OCR work in general with Docling?

For the user interface; I want the current set of ocr controls in an upper row, while a set of controls for VLM based OCR is in a lower row, where each set of controls being toggled by a pair of radiobuttons.

Furthermore I want a checkbox for whether or not images should be extracted from the source scanned document. Supposedly using "generate_picture_images = True" would work for this, but does that also count for VLM based OCR?
----------------------------------------------------------------------------------------------------------------------------------
Prompt 03 - Images in MD Views
----------------------------------------------------------------------------------------------------------------------------------
I want to have the option to choose a VLM based OCR engine as well (such as SmolDocling or GraniteDocling), what would be the best option for integrating that in the existing project? How do I manage the user using an OpenAI-compatible based model provider? How do VLM models for OCR work in general with Docling?
----------------------------------------------------------------------------------------------------------------------------------
Prompt 04 - Translation Module
----------------------------------------------------------------------------------------------------------------------------------
Come up with a plan for integrating translation into this project.

Translation can be done by Argos Translate (source: https://github.com/argosopentech/argos-translate-gui/tree/main). Translation should use the in-memory intermediate file format (either as a result of performing OCR on a scanned document, or from directly loading in a json file from a previous OCR conversion) as the input. The resultant translation output should not overwrite this intermediate format, but instead create an intermediate format of it's own.

The Save button should be replaced with a submenu to accomadate whether the user wants to save the OCR output or the translation output. 
The two options in the save submenu should be something like "Save Scanned" and "Save Translated".
Considering the only difference between these options (and possible future options) is which in-memory intermediate format is taken as the input for saving, it should be possible to share nearly all functionality.

Currently the main toolbar has a translation groupbox, this should contain the controls for source and destination language (both being a dropdown list), a "Start" button to start the translation and a "Manage Packages" button that brings up a window which shows downloadable language packages for Argos.
This is the official reference implementation using PyQt5: https://github.com/argosopentech/argos-translate-gui/tree/main

Furthermore, hook up the output of the translation in the same manner to MD View 2, as is done for the OCR output to MD View 1.

When any questions, inconsistencies and/or clarifications are encountered, first consult with me.
