# SvaraAI Assignment Answers

## 1. If you only had 200 labeled replies, how would you improve the model without collecting thousands more?

I would use data augmentation techniques such as back-translation, synonym replacement, and paraphrasing to artificially expand the dataset. Additionally, I would implement transfer learning with pre-trained language models and use techniques like few-shot learning or data-efficient fine-tuning to maximize performance from limited data. Cross-validation and careful hyperparameter tuning would also be essential to avoid overfitting.

## 2. How would you ensure your reply classifier doesn't produce biased or unsafe outputs in production?

I would implement a multi-layered approach including: (1) Careful curation and balancing of training data to reduce demographic biases, (2) Regular bias testing using diverse test sets and fairness metrics, (3) Adding a content filtering layer that flags potentially problematic outputs, and (4) Implementing human oversight for critical decisions with an appeal mechanism for users to challenge incorrect classifications.

## 3. Suppose you want to generate personalized cold email openers using an LLM. What prompt design strategies would you use to keep outputs relevant and non-generic?

I would use prompt engineering strategies including: (1) Providing specific context about the recipient's industry, role, and recent activities, (2) Using few-shot examples of high-quality openers to guide the model, (3) Including constraints to avoid generic phrases and enforce personalization, and (4) Implementing a two-stage process where the LLM generates multiple options and a ranking system selects the most personalized and relevant one.