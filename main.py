from stt import create_groq_stt, create_local_stt
from intent import create_classifier
from tools import create_executor

stt = create_groq_stt()
clf = create_classifier(model="mistral:latest")
exe = create_executor(model="mistral:latest", output_dir="output")

stt_result = stt.from_microphone(duration=7)
clf_result = clf.classify(stt_result.text)
exe_result = exe.execute_all(clf_result.intents)

for tr in exe_result:
    print(tr.tool_used)
    print(tr.action_taken)
    print(tr.output)
    print(tr.filepath)