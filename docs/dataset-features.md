# Dataset features

`ML/ml_balanced.csv` holds 208,862 URLs, half legitimate (`label` 0) and half phishing (`label` 1), with 49 features each.

## Features that carry information (24)

The descriptions follow the extraction code in `server/ml_model.py`.

| Feature | Meaning | Range in the dataset |
| --- | --- | --- |
| `url_has_ip` | Host is an IP address | 0 to 1 |
| `url_length` | Number of characters in the URL | 7 to 2314 |
| `url_length_flag` | URL is longer than 75 characters | 0 to 1 |
| `uses_url_shortener` | Host is a known link shortener | 0 to 1 |
| `url_has_at_symbol` | URL contains @ | 0 to 1 |
| `url_double_slash_redirect` | Path or query contains // | 0 to 1 |
| `url_prefix_suffix_dash` | Host contains a dash | 0 to 1 |
| `url_subdomain_count` | Number of subdomains | 0 to 19 |
| `url_subdomain_flag` | Two or more subdomains | 0 to 1 |
| `ssl_final_state` | Certificate check: 1 valid, 0 no HTTPS or no answer, -1 invalid | 0 to 1 |
| `non_standard_port` | Port check. 1 means the port is standard (80, 443 or not given) | 0 to 1 |
| `https_in_domain_token` | Host name contains "https" | 0 to 1 |
| `url_special_char_count` | Special characters in the path and query | 0 to 166 |
| `url_has_suspicious_kw` | URL contains a word such as login, verify or paypal | 0 to 1 |
| `url_dot_count` | Number of dots in the URL | 0 to 32 |
| `domain_length` | Length of the registered domain | 0 to 240 |
| `domain_has_numerics` | Domain name contains digits | 0 to 1 |
| `tld_suspicious` | Ending is often used for phishing, such as .tk or .xyz | 0 to 1 |
| `domain_entropy` | Shannon entropy (randomness) of the domain | 0 to 5.0377 |
| `domain_dot_count` | Number of dots in the host | 0 to 20 |
| `html_abnormal_url` | Host name does not appear in the page HTML | 0 to 1 |
| `sec_ssl_state` | Copy of ssl_final_state | 0 to 1 |
| `sec_tld_suspicious` | Copy of tld_suspicious | 0 to 1 |
| `sec_has_suspicious_kw` | Copy of url_has_suspicious_kw | 0 to 1 |

## Features with one constant value (25)

These have the same value in every row of the dataset, so the model cannot learn from them. They need outside services or a page download that was not available when the data was collected.

`domain_reg_length_flag`, `favicon_external`, `dns_record_exists`, `domain_age_flag`, `web_traffic_flag`, `pagerank_flag`, `google_index_flag`, `links_pointing_flag`, `statistical_report_flag`, `html_external_req_ratio`, `html_anchor_url_ratio`, `html_links_meta_script`, `html_sfh_suspicious`, `html_submits_to_email`, `html_redirect_count`, `html_status_bar_custom`, `html_disables_right_click`, `html_uses_popup`, `html_uses_iframe`, `html_form_count`, `sec_domain_age_flag`, `sec_dns_record_exists`, `sec_web_traffic_flag`, `sec_links_pointing_flag`, `sec_statistical_report_flag`
