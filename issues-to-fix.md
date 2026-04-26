These are the issues to fix:

1. The design is very poor. For example, the "Position details" doesn't need to
   be a collapsible.
2. When the AI is doing its job, there is a "Thinking..." text which I think is
   very simple. It should have a loader and an animation (like the ellipses can
   be animated). Then, once the text starts streaming, it shouldn't be there.
3. The copy button is really bad. The copy button should be in each message
   whether user's or AI's. That one single button should copy the text of that
   user. It shouldn't copy the whole thing. It's like what it is in all AI chat
   applications.
4. There is a this wide horizontal rule. I don't know why it's thick as well.
   This needs to go away.
5. The "Evaluate Session" button is too long. This should be a simple plain
   button with the minimal width fitting the text of the button. The primary
   color used in the whole is wrong. It should be black. Currently, the button
   looks like the primary action rather than a shortcut. I want something like
   chatbots do, provide shortcuts in their messages. The button also goes
   upwards when I type a message and send it. That is the say, the message is
   appended below the button. You have to place the button to somewhere better
   place instead. Maybe on the sidebar "Session" section is better. Also, the
   button should be in disabled loading state while the session is being
   evaluated. Once, it's evaluated the button should go away.
6. The retry message should only be available on the latest message. It looks
   like it's available on the message before the latest one. Maybe, we can save
   the message first, and then maybe update when needed depending on what action
   is performed.
7. The guardrail needs to be fixed. In the conversational mode, if the user
   doesn't hold its position, the AI should quickly call that out. I think the
   prompt is there, but I don't maybe something is wrong.
8. The summarization can be handled earlier than 3000 tokens because ollama's
   context is only 4096 and it may be truncating those things. We need to have a
   better summarization techniques.
9. On the Session sidebar, you need to change the UI elements. Instead of
   "Session", you can say, Session Detail. You can have the position that the AI
   has generated there. Like Your position and AI position.
10. In the conversational mode the AI should directly speak to the user as "You"
    and not "the user". It's a conversation, right?
11. Instead of using exit or quit in cli to end the session and evaluate, you
    should use command like /exit or /quit. In the UI, that can be excluded
    since we already have the button.
12. The retry mechanism for evaluate session seems broken. It doesn't show any
    feedback in the UI. Furthermore, it is taking too much of time.

---

1. The date parsing should be in local time. It looks like the UTC time is
   displayed instead.
