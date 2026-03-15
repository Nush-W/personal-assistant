import json

from openai import OpenAI
import os
import dotenv
from tinydb import TinyDB, Query
from enum import Enum
import re

dotenv.load_dotenv()

CLIENT = OpenAI(
    base_url=os.getenv("OPENAI_BASE_URL"),
    api_key=os.getenv("OPENAI_API_KEY")
)

MODEL = "gpt-4o-mini"

EXCLUDED_TYPES = ["function_call", "function_call_output"]


class ContextManager:
    def __init__(self):
        self.messages: list[dict] = []
        
    def add_user_message(self, message: str):
        self.messages.append({
            "role": "user", "content": message
        })
    
    def update_messages(self, messages: list[dict]):
        self.messages = messages
        self.compact()

    def get_repr(self):
        """Function for showing context for easier solving of optional tasks"""
        msgs = []
        for elem in self.messages:
            if type(elem) is dict:
                if 'role' in elem:
                    msgs.append(elem['role'] + ': ' + elem['content'][:15] + '...')
                else:
                    msgs.append(elem['type'] + ': ' + elem['output'][:15] + '...')
            else:
                msgs.append(str(elem.type))
        return 'Context:\n\t' + "\n\t".join(msgs) + '\n-------'
    
    def get_context(self) -> list[dict]:
        return self.messages.copy()

    def compact(self):
        """Remove messages which are function calls or function call outputs"""
        def get_type(m):
            if isinstance(m, dict):
                return m.get("type")
            return getattr(m, "type")

        self.messages = [m for m in self.messages if get_type(m) not in EXCLUDED_TYPES]
    
    def reset(self):
        self.messages = []


class MatchType(Enum):
    EQ = "eq"
    CONTAINS = "contains"
    

class StatusType(Enum):
    TODO = "to-do"
    IN_PROGRESS = "in-progress"
    DONE = "done"


def sanitise(s: str) -> str:
    temp_s = s.replace(' ', '').lower()
    if temp_s == "todo":
        return StatusType.TODO.value
    if temp_s == "inprogress":
        return StatusType.IN_PROGRESS.value
    return s


class TasksStore:
    def __init__(self):
        self.db = TinyDB('tasks.json')
        
    def create_task(self, name: str, status: str) -> str:
        """Creates a task in the db with given name and status"""
        status = sanitise(status)
        task = {
            "name": name,
            "status": status
        }
        self.db.insert(task)
        return f"Created task: {task}"

    def find_task(self, key: str, value: str, match: MatchType = MatchType.EQ) -> str:
        """Find a task in the db by field using an exact match or pattern."""
        query = Query()
        value = sanitise(value)

        if match == MatchType.CONTAINS.value:
            tasks = self.db.search(query[key].matches(value, flags=re.IGNORECASE))
        else:
            tasks = self.db.search(query[key] == value)

        if tasks:
            return f"Found tasks: {tasks} by key: {key} and value: {value}"
        return f"No task found for key: {key} and value: {value}"

    def update_task_status(self, name: str, new_status: str) -> str:
        """Update a task status in the db by name and new status."""
        query = Query()
        new_status = sanitise(new_status)
        task_ids = self.db.update({"status": new_status}, query.name == name)
        if task_ids:
            return f'Updated task "{task_ids[0]}" with new status: "{new_status}"'
        return f'Could not update task "{name}"'

    def flush(self):
        """Clears all records in db."""
        self.db.truncate()
    
    
class PersonalAssistant:
    def __init__(self):
        """The Personal Assistant LLM"""
        self.tools = [
            {
                "type": "function",
                "name": "find_task",
                "description": "Find a task in the db by field using an exact match or pattern.",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "key": {
                            "type": "string",
                            "description": "Name of the field to search by (e.g., 'name' or 'status')",
                        },
                        "value": {
                            "type": "string",
                            "description": "Value of the field to search for"
                        },
                        "match": {
                            "type": "string",
                            "description": "Query type",
                            "enum": ["eq", "contains"]
                        },
                    },
                    "required": ["key", "value"],
                }
            },
            {
                "type": "function",
                "name": "create_task",
                "description": "Creates a task in the db with given name and status",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "name": {
                            "type": "string",
                            "description": "Name of the task"
                        },
                        "status": {
                            "type": "string",
                            "description": "Status of the task",
                            "enum": ["to-do", "in-progress", "done"]
                        }
                    },
                    "required": ["name", "status"]
                }
            },
            {
                "type": "function",
                "name": "update_task_status",
                "description": "Update a task status in the db by name and new status.",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "name": {
                            "type": "string",
                            "description": "Name of the task"
                        },
                        "new_status": {
                            "type": "string",
                            "description": "New Status of the task",
                            "enum": ["to-do", "in-progress", "done"]
                        }
                    },
                    "required": ["name", "new_status"]
                }
            }
        ]
        # to store data
        self.tasks_store = TasksStore()
        
        self.tool_map = {
            "find_task": self.tasks_store.find_task,
            "create_task": self.tasks_store.create_task,
            "update_task_status": self.tasks_store.update_task_status
        }
        # to manage context
        self.context_manager = ContextManager()
        
    def send_message(self, message: str) -> str:
        self.context_manager.add_user_message(message)
        context = self.context_manager.get_context()
        context = self._call_llm(context)
        self.context_manager.update_messages(context)
        return context[-1].content[0].text
    
    def _call_llm(self, messages: list[dict]) -> list[dict]:
        response = CLIENT.responses.create(
            model=MODEL,
            input=messages,
            tools=self.tools
        )
        messages += response.output
        
        if response.output[0].type == "message":
            return messages

        # if not message, execute tool calls
        for item in response.output:
            if item.type == "function_call":
                tool_result = self.tool_map[item.name](
                    **eval(item.arguments)
                )
                messages.append({
                    "type": "function_call_output",
                    "call_id": item.call_id,
                    "output": json.dumps({"tool_response": tool_result})
                })

        return self._call_llm(messages)

    def flush(self):
        self.tasks_store.flush()
        self.context_manager.reset()
        

def main():
    """Main conversation loop"""
    assistant = PersonalAssistant()
    while True:
        try:
            user_input = input("User: ").strip()
            if not user_input:
                continue
            
            # Process special commands
            if user_input == "/q":
                break
            elif user_input == "/flush":
                assistant.flush()
                print("[INFO] Flushed")
                continue
            
            # Process normal message
            response = assistant.send_message(user_input)
            print(f"Assistant: {response}")
        except KeyboardInterrupt:
            print("\nGoodbye!")
            break


if __name__ == "__main__":
    main()
