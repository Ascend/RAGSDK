from paddle.base import libpaddle
from mx_rag.embedding.local import text_embedding
from mx_rag.graphrag.multimodal import MultimodalConfig
from mx_rag.graphrag.multimodal.openai_embedding import OpenAIEmbedding
from mx_rag.graphrag.multimodal.parser import DocumentParser
from mx_rag.llm import Text2TextLLM, Img2TextLLM
from mx_rag.utils import ClientParam


# 1. 测试Qwen/Qwen3-VL-Embedding-8B 图像 Embedding
# 取消环境所有代理，访问转发ip, model_name可不填
embed = OpenAIEmbedding("http://80.253.234.138:9000/v1", "Qwen/Qwen3-VL-Embedding-8B")
imaged_embedding = embed.run_image(["/home/y00580912/yihao/test_image.PNG"])
print(len(imaged_embedding),len(imaged_embedding[0]))
text_embedding = embed.run_text(["你好，这是一段测试文本。", "Hello world."])
print(len(text_embedding),len(text_embedding[0]))
# 测试文本 Embedding
# print(embed.run_text(["你好，这是一段测试文本。", "Hello world."]))

# 2. 测试qwen2.5-72B-instruct
llm = Text2TextLLM(base_url="http://80.48.9.74:8000/v1/chat/completions", model_name="qwen2.5-72B-instruct",
                   client_param=ClientParam(use_http=True))
print(llm.chat("你好！"))

# 3. 测试MinerU
config=MultimodalConfig(parser_server="http://80.253.234.138:8088/", vlm_servers=[["http:fake"]], vlm_model_name="fake")
parser = DocumentParser(config)
md_files, image_files = parser.parse(["/home/y00580912/test617/testdata/2024llm_simple.pdf"])
print(md_files)
print(image_files)

# 4. 测试Qwen3-VL-8B-Instruct
llm = Img2TextLLM(base_url="http://80.253.234.138:9999/v1/chat/completions", model_name="Qwen3-VL-8B-Instruct",
                  prompt="What is the text in the illustration?", client_param=ClientParam(use_http=True))
# image_url只支持base64的,并且有校验，换成真实的base64
print(llm.chat(image_url={"url":"data:image/png;base64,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"},
               sys_messages=[{"role": "system", "content": "You are a helpful assistant."}]))