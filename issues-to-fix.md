The summarization flow is not working as expected.

Firstly - it should be the same as how other agents are in the UI like the Coach
agent.

I want the content under Summarizer agent's turn. Then, do the chunk response
similar to the coach. Also, for unknown reasons, the history is being summarized
twice. This needs fixing as well.

For evaluator, I am not able to see the answer. It's just stuck at Thinking....
This should have similar behavior like the research feature where the raw
response is shown streamed instead of the Thinking... once it starts generating
the text. This works alternative to static Thinking... text. Once, the
evaluation data appears, it should have the rendered evaluation in the
"Evaluator" agents turn, and then end the conversation capability.

On a side note, fix `st.components.v1.html` will be removed after 2026-06-01.
Please replace `st.components.v1.html` with `st.iframe`.
