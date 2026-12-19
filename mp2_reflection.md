# MP2 reflection

## What worked

The pipeline ran from document ingestion through retrieval and generated
answers with source and section citations. In the latest five-question
validation, the expected story appeared in the retrieved results for all five
questions, and four answers cited the expected story. My question about
John Clay and the pawnshop received an answer that explained the tunnel and
the bank, with citations.

## What did not work

The first predefined question was refused, even though its expected story
was retrieved. The answer about Julia's room mentioned the bell-rope,
ventilator and fixed bed, but did not explain the snake's route and included
speculation about the lamp. The blue carbuncle answer explained how the gem
entered the goose, but did not give the full trail through the Alpha Inn,
Breckinridge and Mrs Oakshott. Finding the right story was not enough to
produce a complete answer.

## What I would change

I would inspect the actual retrieved passages for the incomplete answers to
see whether the necessary details reached the model. Then I would try
adjusting the number of retrieved chunks or chunking settings and compare
the answers and citations on the same questions. If chunk settings change,
I would re-ingest before testing again. I would also manually verify each
answer against its cited text rather than relying only on keyword scores.

## One surprise

One result worth reflecting on is that retrieval Hit@3 was 100%, while one
question was refused and some answers were incomplete. The hit score checks
whether the correct story filename was retrieved; it does not prove that the
specific passage contained all the details needed for an answer.
