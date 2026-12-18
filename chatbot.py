
import dotenv
import os
from openai import OpenAI
dotenv.load_dotenv()
import tiktoken

class Chatbot:
    def __init__(self):
        api_key = os.getenv("GROQ_API_KEY")
        if not api_key:
            raise ValueError("GROQ_API_KEY is missing!")

        self.client = OpenAI(
        api_key=api_key,
        base_url="https://api.groq.com/openai/v1"
        )

        self.messages=[
        {'role':'system','content':'You are a helpful assistant. Your name is GPT lite.Introduce yourself.'}
    ]
        self.total_tokens=0
        self.input_tokens=0
        self.output_tokens=0

        self.iteration=0

    def bot(self, message):
        
        self.messages.append(
            {"role":"user","content":message})

        response=self.client.chat.completions.create(
            model='openai/gpt-oss-20b',
            messages=self.messages,
            stream=True,
            stream_options={"include_usage": True})

        response_text=""
        for chunk in response:
            if chunk.choices:
                delta=chunk.choices[0].delta.content
                if delta:
                    print(delta,end='',flush=True)
                    response_text+=delta  

            if chunk.usage:
                self.total_tokens += chunk.usage.total_tokens
                self.input_tokens += chunk.usage.prompt_tokens
                self.output_tokens += chunk.usage.completion_tokens

        print()
        
        self.messages.append({
        "role":"assistant",
        "content":response_text
        })

        self.iteration += 1
        if self.iteration % 5 == 0:
            self.summary()
        return response_text

    def summary(self):
        if self.iteration%5 != 0:
            return
        system_message=[m for m in self.messages if m['role']=='system']
        other_messages=[m for m in self.messages if m['role']!='system']
        early_messages,late_messages=(other_messages[0:5],other_messages[5:])
        response=self.client.chat.completions.create(
                    model='openai/gpt-oss-20b',
                    messages=[{'role':'system','content':'summarize the following conversation in 2-3 sentences. Keep the summary concise and relevant. Do not include any personal information or sensitive data.'},*early_messages])
        summarized_message={
            'role':'system',
            'content':f'''Summary of previous conversation: {response.choices[0].message.content}'''
        }
        self.messages=[*system_message,summarized_message,*late_messages]
        print('Conversation summarized to manage token usage.')

    def conv_loop(self):
        encoding=tiktoken.get_encoding('cl100k_base')
        while True:
            user_input=input('Ask Something: (Type q to terminate): ').strip()
            if not user_input:
                print("Please enter a message.")
                continue
            if user_input.lower()=="q":
                print('See you later!.')
                break
            token_count=len(encoding.encode(user_input))

            if token_count>1000:
                print('Input exceeds 1000 tokens. Please shorten your input.')
                continue

            if self.total_tokens>=4000:
                print('Cumulative Token limit reached. Please clear the conversation or terminate.')
                break

            self.bot(user_input)
    def report(self):
        for message in self.messages:
            print(message)
        #assume 5cents per million token for input and 8 cents per million token for output
        input_cost = (self.input_tokens / 1_000_000) * 0.05
        output_cost = (self.output_tokens / 1_000_000) * 0.08
        print(f'Total tokens used: {self.total_tokens}')
        print(f'Input tokens: {self.input_tokens}')
        print(f'Output tokens: {self.output_tokens}')
        print(f'Estimated cost: ${input_cost + output_cost:.2f}')
def main():
    bot=Chatbot()
    bot.conv_loop()
    bot.report()
if __name__ == "__main__":
    main()