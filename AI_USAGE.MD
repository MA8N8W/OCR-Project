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
I want to have the option to choose a VLM based OCR engine as well (such as SmolDocling or GraniteDocling), what would be the best option for integrating that in the existing project? How do I manage the user using an OpenAI-compatible model provider? How do VLM models for OCR work in general with Docling specifically?
----------------------------------------------------------------------------------------------------------------------------------
Prompt 04 - Translation Module
----------------------------------------------------------------------------------------------------------------------------------
Analyze the current implementation of the translation UI, the dropdown menu labelled "Model" should automatically populate with all available models provided by an OpenAI compatible model provider (e.g.: ollama).

the Source and Destination language textboxes should map to parameters in the default system prompt that is provided to the model when the "Start" button is pressed.

The UI's system prompt button when pressed should open a hovering textbox (meaning it doesn't cause the toolbar's height to change to accomodate the text box), where the default system prompt is set as placeholder text (to indicate to the user what can be written there intuitively).

Translation should work of of the internal intermediate file format gained from either performing OCR in the previous stage or loading a JSON file directly.