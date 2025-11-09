# scripts/create_mock.py
import gzip, shutil

# create a small plain text mock auth file (LANL-like lines)
sample = """1,C625$@DOM1,U147@DOM1,C625,C625,Negotiate,Batch,LogOn,Success
2,C653$@DOM1,SYSTEM@C653,C653,C653,Negotiate,Service,LogOn,Success
3,C660$@DOM1,SYSTEM@C660,C660,C660,Negotiate,Service,LogOn,Success
4,U123@DOM1,U123@DOM1,C100,C200,NTLM,Interactive,LogOn,Fail
5,U123@DOM1,U123@DOM1,C101,C200,NTLM,Interactive,LogOn,Success
6,U124@DOM1,U124@DOM1,C201,C201,Negotiate,Service,LogOn,Success
7,U125@DOM1,U125@DOM1,C202,C202,Negotiate,Interactive,LogOn,Success
"""
# write plain mock file
with open('data/auth_mock.txt', 'w', encoding='utf8') as f:
    f.write(sample)

# gzip it to data/auth.txt.gz
with open('data/auth_mock.txt', 'rb') as f_in:
    with gzip.open('data/auth.txt.gz', 'wb') as f_out:
        shutil.copyfileobj(f_in, f_out)

print('✅ mock files created: data\\auth_mock.txt and data\\auth.txt.gz')
