# LLM error analysis

## qwen2.5-3b_few_shot

Misrouted: 309 of 525 (parse errors: 0).

Most frequent confusions (true → predicted):

- Returns and Exchanges → Technical Support: 82
- Service Outages and Maintenance → Technical Support: 70
- Sales and Pre-Sales → Technical Support: 63

## qwen2.5-3b_zero_shot

Misrouted: 268 of 525 (parse errors: 0).

Most frequent confusions (true → predicted):

- Returns and Exchanges → Technical Support: 61
- Returns and Exchanges → Sales and Pre-Sales: 39
- Sales and Pre-Sales → Technical Support: 37

## Example misclassifications (qwen2.5-3b_few_shot)

**Row 7**: true *Returns and Exchanges*, few-shot *Technical Support*, zero-shot *Technical Support*

> Security Concerns Could you please provide information on the security protocols that are implemented to ensure HIPAA compliance for the storage and transmission of medical data? Particularly, what methods are used to safeguard sensitive patient information?

**Row 9**: true *Returns and Exchanges*, few-shot *Technical Support*, zero-shot *Technical Support*

> Concern Regarding Investment Calculations A financial company is encountering inconsistencies in investment return calculations with H2O.ai SQL Server analytics. The issue might be due to data integration errors or outdated algorithms. To date, the team has reviewed data sources and updated the software, but the inaccuracies persist. Despite attempts to troubleshoot, the problem remains unresolved…

**Row 3**: true *Service Outages and Maintenance*, few-shot *Technical Support*, zero-shot *Service Outages and Maintenance*

> Disruption at Marketing Agency Currently facing service interruptions impacting several tools, which is hindering digital campaigns due to a potential network firewall malfunction.

**Row 14**: true *Service Outages and Maintenance*, few-shot *Technical Support*, zero-shot *Technical Support*

> Report on Security Portal Malfunction: Data Access Refused Last night, the protected portal malfunctioned. Could be due to a software defect or recent update. We've reinitiated the servers and verified the firewall configurations.

**Row 5**: true *Sales and Pre-Sales*, few-shot *Technical Support*, zero-shot *Sales and Pre-Sales*

> Campaign Performance Requires Assistance Hello Customer Support, I am contacting you to share that my latest campaign did not meet expectations and received little engagement. Potential reasons may include incorrect targeting or poor ad content. Despite making some adjustments to the audience and updating the advertisements, I am still seeking your support to enhance the campaign's success. Could …

**Row 10**: true *Sales and Pre-Sales*, few-shot *Technical Support*, zero-shot *Sales and Pre-Sales*

> Enhancing Investment Techniques with Hadoop and Scikit-learn Customer Support, we are interested in optimizing our investment strategies using Apache Hadoop and Scikit-learn. Could you provide insights into the tools and methods that can be used to improve our investment decisions? Specifically, we are keen to learn about applications of machine learning algorithms in portfolio management and risk…
