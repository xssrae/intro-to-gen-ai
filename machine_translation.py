from translate import Translator

# Create a translator object for English to Portuguese
translator = Translator(to_lang='pt')

# Text to be translated
text = 'Hello, how are you?'


# Perform the translation
translation = translator.translate(text)
print('Translated Text:', translation)