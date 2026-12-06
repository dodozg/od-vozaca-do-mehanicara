from openai import OpenAI

klijent = OpenAI(base_url="http://127.0.0.1:8080/v1",
                 api_key="nije-potreban")
odgovor = klijent.chat.completions.create(
    model="gemma",
    messages=[{"role": "user", "content": "Reci dobar dan."}],
)
print(odgovor.choices[0].message.content)
