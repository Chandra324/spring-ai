/*
 * Copyright 2023-present the original author or authors.
 *
 * Licensed under the Apache License, Version 2.0 (the "License");
 * you may not use this file except in compliance with the License.
 * You may obtain a copy of the License at
 *
 *      https://www.apache.org/licenses/LICENSE-2.0
 *
 * Unless required by applicable law or agreed to in writing, software
 * distributed under the License is distributed on an "AS IS" BASIS,
 * WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
 * See the License for the specific language governing permissions and
 * limitations under the License.
 */

package org.springframework.ai.session.advisor;

import java.util.ArrayList;
import java.util.List;

import org.junit.jupiter.api.Test;

import org.springframework.ai.chat.client.ChatClient;
import org.springframework.ai.chat.client.advisor.api.Advisor;
import org.springframework.ai.chat.messages.Message;
import org.springframework.ai.chat.messages.MessageType;
import org.springframework.ai.chat.prompt.Prompt;
import org.springframework.ai.document.Document;
import org.springframework.ai.rag.advisor.RetrievalAugmentationAdvisor;
import org.springframework.ai.session.DefaultSessionService;
import org.springframework.ai.session.InMemorySessionRepository;
import org.springframework.ai.session.SessionService;

import static org.assertj.core.api.Assertions.assertThat;

/**
 * The session advisors together with a {@link RetrievalAugmentationAdvisor}, which
 * rewrites the current user message of every request.
 * <p>
 * Documents what the model is sent on a later turn: a provider that checks the replayed
 * history against the request it answered, such as the reasoning replay of the OpenAI
 * Responses API, can only accept the history if both are the same.
 *
 * @author Chandra Sekhar Reddy
 */
class SessionRetrievalAugmentationTests {

	private static final String CONTEXT = "Local reference document.";

	private final ScriptedChatModel model = new ScriptedChatModel();

	private final SessionService sessionService = DefaultSessionService.builder()
		.sessionRepository(InMemorySessionRepository.builder().build())
		.build();

	@Test
	void replayedUserMessageIsNotTheAugmentedOneTheModelAnswered() {
		List<Advisor> advisors = new ArrayList<>(SessionAdvisors.builder(this.sessionService).build());
		advisors.add(RetrievalAugmentationAdvisor.builder()
			.documentRetriever(query -> List.of(new Document(CONTEXT)))
			.build());
		ChatClient client = ChatClient.builder(this.model).defaultAdvisors(advisors).build();
		this.model.thenAnswer("Answer one.").thenAnswer("Answer two.");

		client.prompt().user("Question one").advisors(SessionAdvisors.session("s1")).call().content();
		client.prompt().user("Question two").advisors(SessionAdvisors.session("s1")).call().content();

		Prompt first = this.model.prompts().get(0);
		Prompt second = this.model.prompts().get(1);

		// What the model answered on the first turn: the question with the retrieved
		// context
		String answeredMessage = userTexts(first).get(0);
		assertThat(answeredMessage).contains("Question one").contains(CONTEXT);

		// What the second turn replays for that same message: the question as the user
		// sent it, stored before the retrieval advisor rewrote it
		List<String> secondTurnUserTexts = userTexts(second);
		assertThat(secondTurnUserTexts.get(0)).isEqualTo("Question one");
		assertThat(secondTurnUserTexts.get(0)).isNotEqualTo(answeredMessage);

		// The new message of the second turn is augmented again
		assertThat(secondTurnUserTexts.get(1)).contains("Question two").contains(CONTEXT);
	}

	private static List<String> userTexts(Prompt prompt) {
		return prompt.getInstructions()
			.stream()
			.filter(message -> message.getMessageType() == MessageType.USER)
			.map(Message::getText)
			.toList();
	}

}
